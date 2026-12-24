# cbb-transfer-value

A men's college basketball transfer portal **risk** model, built on public Bart Torvik
data with DuckDB, scikit-learn and Streamlit.

## What it answers

Not "how many minutes will this transfer play" — that turned out to be mostly a
prediction of a coach's future rotation decision, and a regression on it explained
about 6% of the variance in a held-out season.

Instead: **how likely is this transfer to fall short of a starter's workload at his
new school**, expressed as a calibrated probability, with a conditional range for the
minutes if he does play.

## How it does

Trained on 2023-2025 transfers, scored out-of-sample on 2026 (n = 982):

| Metric | Value |
| --- | --- |
| Ranking accuracy (AUC) | 0.663 |
| Brier score | 0.230 (vs 0.249 for always predicting the base rate) |
| 80% band coverage | 80.1% against an 80% target |
| Riskiest fifth vs safest fifth | 70% busted vs 29% |

Sorting 2026 transfers into five risk groups separates their *actual* average minutes
share by 20 points, from 58.0% in the safest group down to 37.9% in the riskiest, and the
predicted rate tracks the actual rate closely in every group:

| Risk group | Model said | Actually busted | Avg actual min % |
| --- | --- | --- | --- |
| 1 safest | 28.4% | 28.9% | 58.0 |
| 2 | 36.6% | 35.7% | 54.8 |
| 3 | 44.5% | 45.4% | 50.7 |
| 4 | 53.0% | 51.0% | 46.3 |
| 5 riskiest | 66.7% | 69.5% | 37.9 |

### On calibration

Fitted on pooled seasons, the raw classifier under-predicts the next season's bust rate
by about four points, consistently: +4.4 in 2025 and +4.3 in 2026. Calibrating inside the
training data does not find it, because the bias only appears across a season boundary —
sklearn's `CalibratedClassifierCV` moved expected calibration error from 4.49% to 4.32%,
which is noise.

`model._calibration_shift` instead holds out the most recent training season, fits on
everything before it, and measures the shortfall as a single log-odds offset. On 2026
that correction is +0.178 and it cuts expected calibration error to **3.28%**, bringing the
mean prediction to 45.9% against an actual 46.1%. It is one number, it recomputes itself
whenever a season is added, and because it is an intercept it leaves the per-factor
attribution in the app exactly as it was.

The app shows the full calibration table rather than hiding it.

The strongest signals are **where a player lands and what position he plays**, not how
good he was. Returning minutes at the destination and being a big both raise bust risk
more than prior production lowers it.

## Layout

```
app.py                  Streamlit app
model.py                features, fitting, scoring — single source of truth
scripts/load_torvik.py  pull raw Torvik seasons into DuckDB
scripts/append_2026.py  append a manually downloaded season
scripts/train_model.py  fit and print the holdout scorecard
sql/                    cleaning, transfer pairing, feature construction
app_data/transfers.csv  the modelling frame the app ships with
```

```bash
pip install -r requirements.txt
python scripts/train_model.py   # scorecard
streamlit run app.py            # the app
```

## Known limitations

- Torvik only lists players who appeared in a game, so transfers who enrolled and never
  played are missing from the data entirely. "Bust" here means *fell short*, not *never
  played*, and the true washout rate is higher than anything reported.
- Conference level is a two-bucket flag (power six vs everyone else), which treats very
  different moves as equivalent.
- Returning minutes are team-wide rather than position-specific, so the model cannot see
  who is directly ahead of a player on the depth chart.
- Nothing about NIL, retention money, recruiting pedigree, injury history or a coaching
  change at the destination is included. All four matter.

Public-data model built for analysis, not a personnel decision tool.
