"""Fit the transfer portal risk model and print an honest holdout scorecard.

Reads app_data/transfers.csv, which scripts/export_app_data.py writes from DuckDB.
Keeping the database step in one place means this runs in a clean checkout and
cannot disagree with the data the app ships with. Re-run export_app_data.py first
if the SQL has changed.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import (  # noqa: E402
    BUST_THRESHOLD, REQUIRED, build_features, calibration_table,
    evaluate, fit_models, lift_table, predict_frame,
)

HOLDOUT = 2026
CSV = "app_data/transfers.csv"


def load() -> pd.DataFrame:
    if not os.path.exists(CSV):
        sys.exit(f"{CSV} not found. Run scripts/export_app_data.py first.")
    df = pd.read_csv(CSV)
    print(f"loaded {len(df)} rows from {CSV}")
    if df["min_pct"].min() >= 19.99:
        print(
            "WARNING: lowest min_pct is 20.0, so the sample still looks filtered on "
            "the outcome. Check sql/03_features.sql and re-run export_app_data.py.",
            file=sys.stderr,
        )
    return df.dropna(subset=REQUIRED)


def main() -> None:
    df = load()
    train = df[df["season"] < HOLDOUT]
    test = df[df["season"] == HOLDOUT]
    print(f"train 2023-{HOLDOUT - 1}: {len(train)} rows   holdout {HOLDOUT}: {len(test)} rows")

    risk, quantiles = fit_models(train)
    test = predict_frame(test, risk, quantiles)
    s = evaluate(test)

    print(f"\n=== holdout {HOLDOUT} — target: finishes under {BUST_THRESHOLD:.0f}% of minutes ===")
    print(f"  base rate          {s['base_rate'] * 100:5.1f}%")
    print(f"  AUC                {s['auc']:5.3f}")
    print(f"  Brier              {s['brier']:5.3f}   (always-base-rate: {s['brier_null']:.3f})")
    print(f"  80% band coverage  {s['coverage'] * 100:5.1f}%   mean width {s['band_width']:.1f} pts")

    print("\n=== calibration ===")
    print(calibration_table(test).to_string(index=False))
    print("\n=== separation ===")
    print(lift_table(test).to_string(index=False))

    print("\n=== what drives risk (standardized log-odds) ===")
    scaler, logit = risk[0], risk[-1]
    coefs = pd.Series(logit.coef_[0], index=build_features(train).columns)
    for name, c in coefs.sort_values(key=abs, ascending=False).items():
        print(f"  {name:16s} {c:+.3f}")


if __name__ == "__main__":
    main()
