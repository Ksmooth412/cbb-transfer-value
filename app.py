import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from model import (
    BUST_THRESHOLD,
    REQUIRED,
    build_features,
    calibration_table,
    evaluate,
    fit_models,
    lift_table,
    predict_frame,
    predict_risk,
    risk_attribution,
    risk_label,
)

st.set_page_config(page_title="CBB Transfer Portal Risk", layout="wide")

# Most inbound traffic is phones, where the default title and metric sizes eat
# the whole first screen before any content appears.
st.markdown(
    """
    <style>
      @media (max-width: 640px) {
        .block-container { padding-top: 2.5rem !important; padding-left: 1rem !important;
                           padding-right: 1rem !important; }
        h1 { font-size: 1.55rem !important; line-height: 1.2 !important; }
        h2 { font-size: 1.15rem !important; }
        h3 { font-size: 1rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.4rem !important; }
        [data-testid="stMetricLabel"] p { font-size: 0.72rem !important; }
        [data-testid="stMetricDelta"] { font-size: 0.7rem !important; }
        [data-testid="stHorizontalBlock"] { gap: 0.4rem !important; }
        .stTabs [data-baseweb="tab"] { padding-left: 0.5rem !important;
                                       padding-right: 0.5rem !important; font-size: 0.85rem !important; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

HOLDOUT = 2026


@st.cache_data
def load():
    df = pd.read_csv("app_data/transfers.csv").dropna(subset=REQUIRED)
    train = df[df["season"] < HOLDOUT]
    test = df[df["season"] == HOLDOUT]
    risk, quantiles = fit_models(train)
    test = predict_frame(test, risk, quantiles)
    return df, train, test, risk, quantiles, evaluate(test)


df, train, test, risk_model, quantiles, scores = load()

st.title("Men's CBB Transfer Portal Risk Model")
st.caption(
    f"How likely is a transfer to fall short of a starter's workload at his new school? "
    f"Bart Torvik data, 2022-{HOLDOUT}. Trained on 2023-{HOLDOUT - 1}, scored out-of-sample on {HOLDOUT}."
)

c1, c2, c3 = st.columns(3)
c1.metric(f"{HOLDOUT} transfers scored", f"{scores['n']:,}")
c2.metric("Ranking accuracy (AUC)", f"{scores['auc']:.3f}", help="0.50 is a coin flip, 1.00 is perfect.")
c3.metric(
    "Forecast error (Brier)",
    f"{scores['brier']:.3f}",
    f"-{scores['brier_null'] - scores['brier']:.3f} vs base rate",
    delta_color="inverse",
)

tab1, tab2, tab3, tab4 = st.tabs(["Transfers", "Simulator", "Model check", "Trends"])

# ----------------------------------------------------------------- Transfers
with tab1:
    f1, f2 = st.columns([2, 1])
    query = f1.text_input("Search player or school", "")
    move = f2.selectbox("Conference move", ["All", "Stepped up", "Same level", "Dropped down"])

    view = test.copy()
    if query:
        q = query.lower()
        view = view[
            view["player"].str.lower().str.contains(q)
            | view["team"].str.lower().str.contains(q)
            | view["prev_team"].str.lower().str.contains(q)
        ]
    moves = {"Stepped up": 1, "Same level": 0, "Dropped down": -1}
    if move in moves:
        view = view[view["level_jump"] == moves[move]]

    st.subheader("Predicted risk against what actually happened")
    if len(view):
        points = (
            alt.Chart(view)
            .mark_circle(size=55, opacity=0.3)
            .encode(
                alt.X("bust_risk:Q", title="Predicted bust risk", axis=alt.Axis(format="%")),
                alt.Y("min_pct:Q", title=f"Actual minutes share ({HOLDOUT})",
                      scale=alt.Scale(domain=[15, 100])),
                tooltip=[
                    alt.Tooltip("player:N", title="Player"),
                    alt.Tooltip("prev_team:N", title="From"),
                    alt.Tooltip("team:N", title="To"),
                    alt.Tooltip("bust_risk:Q", title="Bust risk", format=".0%"),
                    alt.Tooltip("min_pct:Q", title="Actual min %", format=".1f"),
                ],
            )
        )
        cut = (
            alt.Chart(pd.DataFrame({"y": [BUST_THRESHOLD]}))
            .mark_rule(strokeDash=[5, 5], color="#999")
            .encode(y="y:Q")
        )
        st.altair_chart(points + cut, use_container_width=True)
        st.caption(
            f"The dashed line is the {BUST_THRESHOLD:.0f}% bust threshold. "
            "Risk rising left to right should pull the cloud downward, and it does."
        )

    cols = {
        "player": "Player",
        "prev_team": "From",
        "team": "To",
        "bust_risk": "Bust risk",
        "proj_low": "Low",
        "proj_mid": "Projected min %",
        "proj_high": "High",
        "min_pct": "Actual min %",
        "team_ret_pct": "Returning min % at destination",
    }
    table = view[list(cols)].rename(columns=cols).sort_values("Bust risk", ascending=False)
    table["Bust risk"] = table["Bust risk"] * 100
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Bust risk": st.column_config.ProgressColumn(
                "Bust risk", format="%.0f%%", min_value=0, max_value=100
            ),
            "Player": st.column_config.TextColumn(width="medium"),
            "From": st.column_config.TextColumn(width="medium"),
            "To": st.column_config.TextColumn(width="medium"),
            "Low": st.column_config.NumberColumn(format="%.0f", help="10th percentile"),
            "Projected min %": st.column_config.NumberColumn(format="%.0f"),
            "High": st.column_config.NumberColumn(format="%.0f", help="90th percentile"),
            "Actual min %": st.column_config.NumberColumn(format="%.1f"),
            "Returning min % at destination": st.column_config.NumberColumn(format="%.0f"),
        },
    )

# ----------------------------------------------------------------- Simulator
with tab2:
    st.subheader("Score a hypothetical transfer")
    s1, s2 = st.columns(2)
    prev_min = s1.slider("Previous minutes share (%)", 20.0, 95.0, 65.0, 1.0)
    prev_ortg = s1.slider("Previous offensive rating", 85.0, 140.0, 110.0, 0.5)
    prev_usage = s1.slider("Previous usage rate (%)", 10.0, 35.0, 20.0, 0.5)
    move_label = s2.selectbox("Conference move", ["Dropped down", "Same level", "Stepped up"], index=1)
    team_ret = s2.slider("Returning minutes at destination (%)", 0.0, 80.0, 25.0, 1.0)
    class_yr = s2.selectbox("Class year", ["Jr", "So", "Sr"], index=0)
    pos_group = s2.selectbox("Position group", ["G", "W", "B"], index=0,
                             help="G guard, W wing, B big")

    row = pd.DataFrame([{
        "prev_min_pct": prev_min,
        "prev_ortg": prev_ortg,
        "prev_usage": prev_usage,
        "level_jump": {"Dropped down": -1, "Same level": 0, "Stepped up": 1}[move_label],
        "team_ret_pct": team_ret,
        "class_yr": class_yr,
        "pos_group": pos_group,
    }])
    X_row = build_features(row)
    p_bust = float(predict_risk(X_row, risk_model)[0])
    lo = float(np.clip(quantiles[0.1].predict(X_row)[0], 0, 100))
    mid = float(np.clip(quantiles[0.5].predict(X_row)[0], 0, 100))
    hi = float(np.clip(quantiles[0.9].predict(X_row)[0], 0, 100))

    m1, m2 = st.columns(2)
    m1.metric(f"Chance he finishes under {BUST_THRESHOLD:.0f}% of minutes", f"{p_bust * 100:.0f}%")
    m2.metric("Risk tier", risk_label(p_bust))
    st.metric("Projected minutes share", f"{mid:.0f}%", f"80% range: {lo:.0f}% to {hi:.0f}%",
              delta_color="off")
    st.caption(
        "The range is wide because the uncertainty is real. A point estimate here would be false precision."
    )

    st.markdown("**What moved the risk, versus an average transfer**")
    chosen = {
        "Conference move": move_label.lower(),
        "Position": {"G": "guard", "W": "wing", "B": "big"}[pos_group],
        "Class year": class_yr,
    }
    st.dataframe(
        risk_attribution(X_row, risk_model, chosen),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Log-odds contributions from the fitted logistic model. The model is linear, so these "
        "sum exactly to the prediction, up to a fixed calibration offset of "
        f"{getattr(risk_model, 'calibration_shift_', 0.0):+.3f} applied to every player."
    )

# --------------------------------------------------------------- Model check
with tab3:
    st.subheader("How good is this model, honestly")
    st.markdown(
        f"On {HOLDOUT} transfers it had never seen, it ranks players at **AUC "
        f"{scores['auc']:.3f}** and its 80% projection band covers the real outcome "
        f"**{scores['coverage'] * 100:.0f}%** of the time against an {80}% target. "
        f"The band averages **{scores['band_width']:.0f} points** wide, which is an honest "
        f"statement about how much is genuinely unknowable at this stage."
    )

    k1, k2 = st.columns(2)
    with k1:
        st.markdown("**Calibration — when it says X%, does X% happen?**")
        st.dataframe(calibration_table(test), use_container_width=True, hide_index=True)
    with k2:
        st.markdown("**Separation — sort by risk, then look at outcomes**")
        st.dataframe(lift_table(test), use_container_width=True, hide_index=True)

    lift = lift_table(test)
    st.caption(
        f"The riskiest fifth busted {lift['Actually busted'].iloc[-1]:.0f}% of the time against "
        f"{lift['Actually busted'].iloc[0]:.0f}% for the safest fifth, and their average actual "
        f"minutes differ by {lift['Avg actual min %'].iloc[0] - lift['Avg actual min %'].iloc[-1]:.0f} "
        "points. Sorting players by risk works even though predicting the exact level does not."
    )

    with st.expander("Method and limitations"):
        st.markdown(
            f"""
**Data.** Bart Torvik advanced player stats, 2022-{HOLDOUT}. A transfer is a player whose team
changes between consecutive seasons. Players are included only if they took at least 20% of
minutes in their prior season, so the model always has a real sample to predict from.

**Target.** Finishing below {BUST_THRESHOLD:.0f}% of available minutes at the new school.

**Design.** Trained on 2023-{HOLDOUT - 1}, scored on {HOLDOUT}, which the model never saw during
fitting. Stage one is a regularized logistic regression for bust risk. Stage two is quantile
regression at the 10th, 50th and 90th percentiles for the conditional minutes band.

**Known limitations.**

- The source only lists players who appeared in a game, so transfers who enrolled and never
  played are absent entirely. Bust risk here means *fell short*, not *never played*, and the
  true rate of washing out is higher than anything shown.
- Conference level is a two-bucket flag (power six against everyone else), which treats a
  MAC-to-MEAC move and a Big East-to-ACC move alike.
- Returning minutes are measured team-wide, not at the player's own position, so the model
  cannot see who is directly in front of him on the depth chart.
- Nothing about NIL, retention money, recruiting pedigree, injury history or a coaching change
  at the destination is in the data. All four plainly matter.

This is a public-data model built for analysis, not a personnel decision tool. It projects a
distribution over outcomes, not a verdict on a player.
"""
        )

# -------------------------------------------------------------------- Trends
with tab4:
    st.subheader("Where you land matters more than what you averaged")
    lvl = (
        df.assign(min_change=df["min_pct"] - df["prev_min_pct"])
        .groupby("level_jump")
        .agg(
            Transfers=("player_id", "count"),
            **{"Avg change in min %": ("min_change", "mean")},
            **{"Avg change in ORtg": ("ortg_change", "mean")},
        )
        .round(1)
        .reset_index()
    )
    lvl["level_jump"] = lvl["level_jump"].map({-1: "Dropped a level", 0: "Same level", 1: "Stepped up"})
    st.dataframe(
        lvl.rename(columns={"level_jump": "Conference move"}),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Players who drop a level gain minutes and efficiency. Players who step up lose roughly "
        "as much as the droppers gain, and pick up almost no efficiency doing it."
    )

    trends = (
        df.groupby("season")
        .agg(transfers=("player_id", "count"), avg_returning=("team_ret_pct", "mean"))
        .round(1)
        .reset_index()
    )
    trends["season"] = trends["season"].astype(str)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Transfers in the data per season**")
        st.altair_chart(
            alt.Chart(trends).mark_bar().encode(
                alt.X("season:N", title=None),
                alt.Y("transfers:Q", title="Transfers"),
                tooltip=["season", "transfers"],
            ),
            use_container_width=True,
        )
    with t2:
        st.markdown("**Average returning minutes at destination (%)**")
        st.altair_chart(
            alt.Chart(trends).mark_line(point=True).encode(
                alt.X("season:N", title=None),
                alt.Y("avg_returning:Q", title="Returning min %"),
                tooltip=["season", "avg_returning"],
            ),
            use_container_width=True,
        )
    st.caption("Roster continuity has roughly halved over four years while portal volume has grown.")

st.divider()
st.caption(
    "Built by Kellen Holmes · [coachkcholmes@gmail.com](mailto:coachkcholmes@gmail.com) · "
    "[LinkedIn](https://linkedin.com/in/kellen-holmes) · "
    "[Source](https://github.com/Ksmooth412/cbb-transfer-value) · "
    "Public-data model, not a personnel decision tool. "
    "Questions, corrections and disagreements all welcome."
)
