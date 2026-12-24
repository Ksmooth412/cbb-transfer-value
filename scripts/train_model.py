# Train on 2023-2025 transfers, test on 2026, and compare models.
import duckdb
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

con = duckdb.connect("data/cbb.duckdb")
for f in ["sql/02_transfers.sql", "sql/03_features.sql"]:
    con.execute(open(f).read())
df = con.execute("SELECT * FROM transfer_features").fetchdf()

BASE_FEATURES = ["prev_min_pct", "prev_ortg", "prev_usage", "level_jump"]
FIT_FEATURES  = BASE_FEATURES + ["team_ret_pct", "pos_ret_min"]
TARGET = "min_pct"

df = df.dropna(subset=FIT_FEATURES + [TARGET])
train = df[df.season < 2026]
test  = df[df.season == 2026].copy()

baseline_mae = mean_absolute_error(test[TARGET], test["prev_min_pct"])

lr_base = LinearRegression().fit(train[BASE_FEATURES], train[TARGET])
lr_base_mae = mean_absolute_error(test[TARGET], lr_base.predict(test[BASE_FEATURES]))

lr_fit = LinearRegression().fit(train[FIT_FEATURES], train[TARGET])
test["pred_min_pct"] = lr_fit.predict(test[FIT_FEATURES])
lr_fit_mae = mean_absolute_error(test[TARGET], test["pred_min_pct"])

gbr = GradientBoostingRegressor(random_state=42).fit(train[FIT_FEATURES], train[TARGET])
gbr_mae = mean_absolute_error(test[TARGET], gbr.predict(test[FIT_FEATURES]))

print(f"Train rows (2023-25): {len(train)}, Test rows (2026): {len(test)}")
print(f"Baseline MAE (last year's min):   {baseline_mae:.2f}")
print(f"Linear Reg (4 features):          {lr_base_mae:.2f}")
print(f"Linear Reg (+ roster fit):        {lr_fit_mae:.2f}")
print(f"Gradient Boosting (+ roster fit): {gbr_mae:.2f}")

print("\nLinear Reg (+ roster fit) coefficients:")
for name, coef in zip(FIT_FEATURES, lr_fit.coef_):
    print(f"  {name:14s} {coef:+.3f}")

print("\nSample 2026 predictions (highest projected minutes):")
cols = ["player", "prev_team", "team", "prev_min_pct", "pred_min_pct", "min_pct"]
print(test.sort_values("pred_min_pct", ascending=False)[cols].head(8).round(1).to_string(index=False))
