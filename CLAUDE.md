# CLAUDE.md

Context for anyone — human or Claude — working on this repo.

## What this is

A men's college basketball transfer portal **risk** model, on public Bart Torvik data.
It answers one question: *how likely is this transfer to fall short of a starter's
workload at his new school?* It outputs a calibrated probability plus a conditional
range for the minutes if he does play.

It is deliberately **not** a minutes-prediction or player-value model. That was the
previous version and it failed — see Hard rules below.

## Commands

```bash
pip install -r requirements.txt

python scripts/load_torvik.py        # pull raw seasons into data/cbb.duckdb
python scripts/append_2026.py        # append a hand-downloaded season CSV
python scripts/export_app_data.py    # rebuild app_data/transfers.csv  <- run after ANY sql/ change
python scripts/train_model.py        # print the holdout scorecard
streamlit run app.py
```

`data/` is gitignored, so a clean checkout has the DuckDB file missing. `train_model.py`
reads the committed CSV and works anyway.

## Architecture

| File | Role |
| --- | --- |
| `model.py` | **Single source of truth** for features, fitting, calibration, scoring |
| `app.py` | Streamlit UI only. Imports everything modelling from `model.py` |
| `scripts/export_app_data.py` | The **only** thing that writes `app_data/transfers.csv` |
| `scripts/train_model.py` | Scorecard. Reads the CSV, never the database |
| `sql/02_transfers.sql` | Names raw Torvik columns, pairs consecutive seasons into transfers |
| `sql/03_features.sql` | Builds the modelling frame |

## Hard rules

**Never filter the sample on `min_pct`.** It is the target. An earlier version had
`WHERE prev_min_pct >= 20 AND min_pct >= 20` in `03_features.sql`, which deleted every
transfer who didn't play before the model ever saw them. It made the model structurally
unable to predict a bench role, compressed every prediction toward the mean, and hid
itself for months behind a respectable-looking error figure. Filtering on
`prev_min_pct` is fine — that conditions on an input. `export_app_data.py` warns if the
floor comes back at 20.0.

**Don't redefine features outside `model.py`.** `app.py` and `train_model.py` both
import `build_features`. Two copies will drift and the drift will be silent.

**Use `predict_risk()`, never `risk.predict_proba()`.** The raw classifier under-predicts
the next season's bust rate by about four points. `predict_risk` applies the calibration
offset; `predict_proba` does not.

**Don't hand-build `app_data/transfers.csv`.** It was hand-built once and the pipeline
couldn't reproduce it. Always go through `export_app_data.py`.

**Raw columns are addressed by position** (`"4" AS min_pct`), because Torvik ships
headerless CSVs. If Torvik reorders columns, every view silently reads the wrong fields.
The width assertion and sentinel checks in `load_torvik.py` are load-bearing — don't
remove them to make a load succeed.

**Group categoricals in the attribution panel.** A dummy at 0 has a real negative
contribution, so showing a per-dummy row labels a guard's prediction with "Big: lowers
risk," which reads as the opposite of the truth. `FACTOR_GROUPS` and `risk_attribution`
exist for this.

**The attribution math is only valid because the model is linear.** If the model class
changes, switch to SHAP rather than leaving a panel that quietly reports a wrong split.

## Honesty requirements

These are product requirements, not style preferences. The project's value is that it
publishes its own weaknesses.

- Report against a **constant baseline**, not just last season's minutes share. The
  `prev_min_pct` baseline scores worse than predicting one number for everybody, so
  "20% better than baseline" was a meaningless claim.
- Keep the calibration and separation tables visible in the app. Don't hide them.
- State the holdout design on the page.
- Phrase output as **group-level**. The model is well calibrated across players and
  unreliable for any individual. Never write copy that says it predicts what one player
  will do.
- Keep the limitations list current.

## Current benchmark

Trained 2023–2025, scored on 2026 (n = 982). If a change moves these materially, find out
why before shipping:

```
AUC                0.663
Brier              0.228   (always-base-rate: 0.249)
80% band coverage  80.1%
calibration shift  +0.178 log-odds (recomputed automatically)
riskiest fifth     69.5% busted   vs   safest fifth 28.9%
```

Tested and rejected, so don't redo these: gradient boosting, HistGradientBoosting and
random forests all score **worse** than the linear model on both 2025 and 2026 holdouts.
`CalibratedClassifierCV` barely moves calibration error (4.49% → 4.32%) because the bias
is across seasons, not inside the training data.

## Known limitations

- Torvik lists only players who appeared in a game, so transfers who enrolled and never
  played are **absent from the data entirely**. "Bust" means *fell short*, not *never
  played*. A roster join would fix this and is the biggest available improvement.
- Conference level is a two-bucket flag (power six vs everyone else), so a MAC-to-MEAC
  move and a Big East-to-ACC move look identical. A continuous conference rating is the
  next best upgrade.
- Returning minutes are team-wide, not position-specific — the model can't see who is
  directly ahead of a player on the depth chart.
- Nothing about NIL, retention money, recruiting pedigree, injury history or a coaching
  change at the destination is included.

## Not in this repo

Career, outreach and marketing material. This repository is public.
