import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="CBB Transfer Portal Value", layout="wide")

FEATURES = ["prev_min_pct", "prev_ortg", "prev_usage", "level_jump", "team_ret_pct", "pos_ret_min"]
TARGET = "min_pct"

@st.cache_data
def load_and_train():
    df = pd.read_csv("app_data/transfers.csv").dropna(subset=FEATURES + [TARGET])
    train = df[df["season"] < 2026]
    test = df[df["season"] == 2026].copy()
    model = LinearRegression().fit(train[FEATURES], train[TARGET])
    test["pred_min_pct"] = model.predict(test[FEATURES]).clip(0, 100)
    test["error"] = (test["min_pct"] - test["pred_min_pct"]).round(1)
    base_mae = mean_absolute_error(test[TARGET], test["prev_min_pct"])
    model_mae = mean_absolute_error(test[TARGET], test["pred_min_pct"])
    return df, train, test, model, base_mae, model_mae

df, train, test, model, base_mae, model_mae = load_and_train()

st.title("Men's CBB Transfer Portal Value Model")
st.caption("Projecting transfer minutes share from Bart Torvik data (2022-2026), DuckDB SQL, and scikit-learn.")

c1, c2, c3 = st.columns(3)
c1.metric("2026 Transfers Evaluated", f"{len(test):,}")
c2.metric("Model Error (MAE)", f"{model_mae:.2f} pts", f"-{base_mae - model_mae:.2f} vs baseline", delta_color="inverse")
c3.metric("Improvement Over Baseline", f"{(1 - model_mae / base_mae) * 100:.1f}%")

tab1, tab2, tab3 = st.tabs(["2026 Transfer Explorer", "What-If Portal Simulator", "Portal Trends (2023-2026)"])

with tab1:
    f1, f2 = st.columns([2, 1])
    query = f1.text_input("Search player or school", "")
    jump_opt = f2.selectbox("Conference move", ["All", "Moved Up (+1)", "Same Level (0)", "Moved Down (-1)"])
    view = test.copy()
    if query:
        q = query.lower()
        view = view[view["player"].str.lower().str.contains(q) | view["team"].str.lower().str.contains(q) | view["prev_team"].str.lower().str.contains(q)]
    jump_map = {"Moved Up (+1)": 1, "Same Level (0)": 0, "Moved Down (-1)": -1}
    if jump_opt in jump_map:
        view = view[view["level_jump"] == jump_map[jump_opt]]

    st.subheader("Projected vs. Actual Minutes Share (2026)")
    st.scatter_chart(view, x="pred_min_pct", y="min_pct", x_label="Projected Min %", y_label="Actual Min %")

    cols = ["player", "prev_team", "team", "level_jump", "team_ret_pct", "prev_min_pct", "pred_min_pct", "min_pct", "error"]
    st.dataframe(view[cols].sort_values("pred_min_pct", ascending=False).round(1), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Project a Transfer's Role at a New School")
    s1, s2 = st.columns(2)
    prev_min = s1.slider("Previous Minutes Share (%)", 20.0, 95.0, 65.0, 1.0)
    prev_ortg = s1.slider("Previous Offensive Rating", 85.0, 140.0, 110.0, 0.5)
    prev_usage = s1.slider("Previous Usage Rate (%)", 10.0, 35.0, 20.0, 0.5)
    move_label = s2.selectbox("Conference Move", ["Moved Down (-1)", "Same Level (0)", "Moved Up (+1)"], index=1)
    team_ret = s2.slider("Target School Returning Minutes (%)", 0.0, 80.0, 25.0, 1.0)

    move_val = {"Moved Down (-1)": -1, "Same Level (0)": 0, "Moved Up (+1)": 1}[move_label]
    row = pd.DataFrame([{
        "prev_min_pct": prev_min,
        "prev_ortg": prev_ortg,
        "prev_usage": prev_usage,
        "level_jump": move_val,
        "team_ret_pct": team_ret,
        "pos_ret_min": float(train["pos_ret_min"].median()),
    }])
    proj = float(model.predict(row)[0].clip(0, 100))
    role = "High-Minute Starter" if proj >= 65 else "Starter / Key Rotation" if proj >= 45 else "Rotation Contributor" if proj >= 30 else "Depth / Situational"

    m1, m2 = st.columns(2)
    m1.metric("Projected Minutes Share", f"{proj:.1f}%")
    m2.metric("Expected Role", role)

    means = train[FEATURES].mean()
    impact = pd.DataFrame({
        "Factor": ["Prior Minutes", "Prior Off. Rating", "Prior Usage", "Conference Move", "Team Returning Min %"],
        "Impact vs. Avg Transfer (pts)": [
            round((row[f].iloc[0] - means[f]) * c, 1)
            for f, c in zip(FEATURES[:5], model.coef_[:5])
        ],
    })
    st.caption("Why this projection moved (points of minutes share vs. the average transfer):")
    st.dataframe(impact, use_container_width=True, hide_index=True)

with tab3:
    trends = df.groupby("season").agg(
        transfers=("player_id", "count"),
        avg_returning_min_pct=("team_ret_pct", "mean"),
    ).round(1)
    t1, t2 = st.columns(2)
    t1.subheader("Usable Transfers per Season")
    t1.bar_chart(trends["transfers"])
    t2.subheader("Avg Returning Team Minutes (%)")
    t2.line_chart(trends["avg_returning_min_pct"])

    st.subheader("Impact of Moving Up or Down a Level (2023-2026)")
    lvl = df.groupby("level_jump").agg(
        transfers=("player_id", "count"),
        avg_min_change=("min_pct", lambda s: (s - df.loc[s.index, "prev_min_pct"]).mean()),
        avg_ortg_change=("ortg_change", "mean"),
    ).round(1).reset_index()
    st.dataframe(lvl, use_container_width=True, hide_index=True)
