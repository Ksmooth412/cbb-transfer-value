"""Feature construction and model fitting for the transfer portal risk model.

Single source of truth: app.py and scripts/train_model.py both import from here
so the two can never drift apart.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Outcome the risk model predicts: finishing below a starter's workload.
BUST_THRESHOLD = 50.0

# Columns that must be present before a row can be modelled.
REQUIRED = [
    "prev_min_pct", "prev_ortg", "prev_usage",
    "level_jump", "team_ret_pct", "min_pct",
]

# Reference categories are dropped on purpose (Jr, guards) so the coefficients
# stay interpretable.
CLASS_LEVELS = ["So", "Sr"]
POS_LEVELS = ["W", "B"]

# One row per thing the user actually chose. Dummies are grouped with their
# interactions so a contribution is never labelled with a category the player
# does not belong to: at x=0 a dummy's contribution is real but negative, and
# showing it as "Big: lowers risk" for a guard reads as the opposite of the truth.
FACTOR_GROUPS = [
    ("Prior minutes share", ["prev_min_pct"]),
    ("Prior offensive rating", ["prev_ortg"]),
    ("Prior usage rate", ["prev_usage"]),
    ("Returning minutes at destination", ["team_ret_pct", "min_x_ret"]),
    ("Conference move", ["jump_down", "jump_up", "min_x_up"]),
    ("Position", ["pos_W", "pos_B"]),
    ("Class year", ["cls_So", "cls_Sr"]),
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-season-known information only. Nothing here leaks the outcome."""
    X = pd.DataFrame(index=df.index)
    X["prev_min_pct"] = df["prev_min_pct"]
    X["prev_ortg"] = df["prev_ortg"]
    X["prev_usage"] = df["prev_usage"]
    X["team_ret_pct"] = df["team_ret_pct"]

    # One-hot rather than a single integer, so a step up and a step down are
    # free to have different sizes instead of being forced into symmetry.
    X["jump_down"] = (df["level_jump"] == -1).astype(int)
    X["jump_up"] = (df["level_jump"] == 1).astype(int)

    cls = df.get("class_yr", pd.Series(index=df.index, dtype=object)).astype(str)
    for c in CLASS_LEVELS:
        X[f"cls_{c}"] = (cls == c).astype(int)

    pos = df.get("pos_group", pd.Series(index=df.index, dtype=object)).astype(str)
    for p in POS_LEVELS:
        X[f"pos_{p}"] = (pos == p).astype(int)

    X["min_x_up"] = df["prev_min_pct"] * (df["level_jump"] == 1)
    X["min_x_ret"] = df["prev_min_pct"] * df["team_ret_pct"] / 100.0
    return X


def _calibration_shift(train: pd.DataFrame) -> float:
    """Correct a systematic across-season optimism in the raw model.

    Fitted on pooled seasons, the classifier under-predicts the bust rate of the
    NEXT season by about four points, consistently. Calibrating inside the
    training data cannot see that, because the bias only appears across a season
    boundary: sklearn's CalibratedClassifierCV moved expected calibration error
    from 4.49% to 4.32%, which is nothing.

    So hold out the most recent training season, fit on everything before it,
    and measure how far the mean predicted log-odds fall short of the actual
    base rate. That single offset is the correction. On the 2026 holdout it cut
    expected calibration error from 4.49% to 3.28% and brought the mean
    prediction from 41.8% to 45.9% against an actual 46.1%.

    Returns 0.0 when there are too few seasons to hold one out.
    """
    seasons = sorted(train["season"].unique())
    if len(seasons) < 2:
        return 0.0

    earlier = train[train["season"] < seasons[-1]]
    recent = train[train["season"] == seasons[-1]]
    if len(earlier) < 200 or len(recent) < 100:
        return 0.0

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    probe.fit(build_features(earlier), (earlier["min_pct"] < BUST_THRESHOLD).astype(int))
    predicted = float(np.clip(probe.predict_proba(build_features(recent))[:, 1].mean(), 1e-6, 1 - 1e-6))
    actual = float(np.clip((recent["min_pct"] < BUST_THRESHOLD).mean(), 1e-6, 1 - 1e-6))
    return float(np.log(actual / (1 - actual)) - np.log(predicted / (1 - predicted)))


def _apply_shift(p: np.ndarray, shift: float) -> np.ndarray:
    if not shift:
        return p
    odds = np.clip(p, 1e-9, 1 - 1e-9)
    return 1.0 / (1.0 + np.exp(-(np.log(odds / (1 - odds)) + shift)))


def fit_models(train: pd.DataFrame):
    """Stage 1: P(bust). Stage 2: 10th / 50th / 90th percentile of minutes."""
    X = build_features(train)
    y_bust = (train["min_pct"] < BUST_THRESHOLD).astype(int)

    risk = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    risk.fit(X, y_bust)
    # Carried on the fitted object so predict_risk and the app pick it up.
    risk.calibration_shift_ = _calibration_shift(train)

    quantiles = {}
    for q in (0.1, 0.5, 0.9):
        quantiles[q] = QuantileRegressor(
            quantile=q, alpha=0.001, solver="highs"
        ).fit(X, train["min_pct"])

    return risk, quantiles


def predict_risk(X: pd.DataFrame, risk) -> np.ndarray:
    """Calibrated bust probability. Always use this rather than predict_proba."""
    return _apply_shift(risk.predict_proba(X)[:, 1], getattr(risk, "calibration_shift_", 0.0))


def predict_frame(df: pd.DataFrame, risk, quantiles) -> pd.DataFrame:
    """Attach risk and the conditional minutes band to a frame of transfers."""
    X = build_features(df)
    out = df.copy()
    out["bust_risk"] = predict_risk(X, risk)
    out["proj_low"] = np.clip(quantiles[0.1].predict(X), 0, 100)
    out["proj_mid"] = np.clip(quantiles[0.5].predict(X), 0, 100)
    out["proj_high"] = np.clip(quantiles[0.9].predict(X), 0, 100)
    return out


def risk_attribution(X_row: pd.DataFrame, risk, chosen: dict) -> pd.DataFrame:
    """Per-factor log-odds contributions against the average transfer.

    Valid because the classifier is linear: the contributions plus the intercept
    and the calibration offset reproduce the prediction exactly. Swap in SHAP if
    the model class ever changes.
    """
    scaler, logit = risk[0], risk[-1]
    z = (X_row.iloc[0].to_numpy(dtype=float) - scaler.mean_) / scaler.scale_
    contrib = pd.Series(z * logit.coef_[0], index=X_row.columns)

    rows = []
    for label, cols in FACTOR_GROUPS:
        value = contrib[[c for c in cols if c in contrib.index]].sum()
        name = f"{label} ({chosen[label]})" if label in chosen else label
        rows.append({"Factor": name, "Effect on risk": round(float(value), 2)})

    out = pd.DataFrame(rows)
    out["Direction"] = np.where(out["Effect on risk"] > 0, "raises risk", "lowers risk")
    return out.reindex(out["Effect on risk"].abs().sort_values(ascending=False).index)


def risk_label(p: float) -> str:
    if p < 0.25:
        return "Low risk"
    if p < 0.40:
        return "Moderate risk"
    if p < 0.55:
        return "Elevated risk"
    return "High risk"


def evaluate(test: pd.DataFrame) -> dict:
    """Honest scorecard for the holdout season."""
    actual = (test["min_pct"] < BUST_THRESHOLD).astype(int)
    base_rate = actual.mean()
    return {
        "n": len(test),
        "base_rate": base_rate,
        "auc": roc_auc_score(actual, test["bust_risk"]),
        "brier": brier_score_loss(actual, test["bust_risk"]),
        "brier_null": base_rate * (1 - base_rate),
        "coverage": float(
            ((test["min_pct"] >= test["proj_low"]) & (test["min_pct"] <= test["proj_high"])).mean()
        ),
        "band_width": float((test["proj_high"] - test["proj_low"]).mean()),
    }


def calibration_table(test: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 0.20, 0.30, 0.40, 0.50, 0.60, 1.0]
    names = ["under 20%", "20-30%", "30-40%", "40-50%", "50-60%", "over 60%"]
    t = test.assign(bucket=pd.cut(test["bust_risk"], bins, labels=names))
    out = t.groupby("bucket", observed=True).agg(
        Players=("bust_risk", "size"),
        **{"Model said": ("bust_risk", lambda s: round(s.mean() * 100, 1))},
        **{"Actually busted": ("min_pct", lambda s: round((s < BUST_THRESHOLD).mean() * 100, 1))},
    )
    return out.reset_index().rename(columns={"bucket": "Risk bucket"})


def lift_table(test: pd.DataFrame) -> pd.DataFrame:
    labels = ["1 safest", "2", "3", "4", "5 riskiest"]
    t = test.assign(group=pd.qcut(test["bust_risk"], 5, labels=labels))
    out = t.groupby("group", observed=True).agg(
        Players=("bust_risk", "size"),
        **{"Model said": ("bust_risk", lambda s: round(s.mean() * 100, 1))},
        **{"Actually busted": ("min_pct", lambda s: round((s < BUST_THRESHOLD).mean() * 100, 1))},
        **{"Avg actual min %": ("min_pct", lambda s: round(s.mean(), 1))},
    )
    return out.reset_index().rename(columns={"group": "Risk group"})
