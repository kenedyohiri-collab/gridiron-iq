# Gridiron IQ — data pipeline + Databricks lakehouse

[![Refresh dashboard data](https://github.com/kenedyohiri-collab/gridiron-iq/actions/workflows/refresh.yml/badge.svg)](https://github.com/kenedyohiri-collab/gridiron-iq/actions/workflows/refresh.yml) · **Latest data:** [`data` branch](https://github.com/kenedyohiri-collab/gridiron-iq/tree/data)

The data engine behind the **Gridiron IQ** NFL dashboard. It pulls current-season data from
[nflverse](https://github.com/nflverse/nflverse-data), rebuilds every stat sheet, re-grades every player,
runs a machine-learning rest-of-season model, and publishes a fresh `data.json`. The dashboard loads that file
when it opens.

```
nflverse (GitHub releases)
   │  weekly player stats 2016→now · play-by-play · schedules/results · rosters · snap counts
   ▼
┌───────────────────────── GitHub Actions (every 6 h) ─────────────────────────┐
│  if Databricks secrets are set:                                              │
│     bundle deploy → job run ──► bronze ─► silver ─► MLflow model ─► gold     │
│                                  (Delta tables in Unity Catalog)             │
│     ◄── model_outputs.json from the exports volume                           │
│  else: train the same model locally                                          │
│  python -m giq_pipeline build  →  data.json + single-file dashboard          │
└──────────────────────────────────────────────────────────────────────────────┘
   ▼
`data` branch: data.json (pulled by any copy of the dashboard, even one opened from your desktop) + latest dashboard file
GitHub Pages (optional, Settings → Pages → Source: GitHub Actions): https://kenedyohiri-collab.github.io/gridiron-iq/
```

## What gets rebuilt each run

| Area | How |
|---|---|
| Receiving, rushing, scrimmage, passing, defense, scoring sheets | Season totals from nflverse weekly stats; games/starts from snap counts; rush & receiving success rates from play-by-play; passing adds EPA/dropback and CPOE |
| Player cards | Headline stats, radar values, radar percentiles (vs. position group), 17-game projections, latest-game note |
| AI grade, tier, position rank | Weighted efficiency + volume composite per position, shrunk toward average for small samples, mapped onto the dashboard's existing 55–97 scale. 30% comes from the ML model's forecast |
| New players | Anyone producing this season who wasn't in the dataset (call-ups, signings, returns from IR) gets a profile |
| Standings | W-L-T, points, SRS, offensive and defensive SRS, strength of schedule, playoff seeds (division winners 1–4, then wild cards) |
| Team power | Records, SRS, projected wins |
| Scoreboard & games | Latest week's finals (scores, records, top performers), next week's slate (kickoffs, spreads, totals), model win probabilities, fair lines and picks vs. sportsbook moneylines |

Contracts, market odds, legacy seasons and HS/recruiting data come from the original dataset and are kept as they are.
The dashboard's in-browser live layer (ESPN scores, Polymarket odds) still runs on top.

## The rest-of-season (ROS) model

*What will this player produce per game for the rest of the season, given what he's done through week W?*

* **Training data:** every player-season 2016–2025 at cutoff weeks 3–13 (≈115k examples)
* **Target:** production per game after the cutoff (PPR points for QB/RB/WR/TE, an IDP impact score for defenders, points for kickers)
* **Features:** games, production per game (season + last 3), targets/carries/attempts per game, yards and TDs per game, EPA per play, tackles and pressure per game, position group
* **Model:** scikit-learn `HistGradientBoostingRegressor`
* **Holdout (2025):** MAE **2.14** vs **2.38** for "keep the current pace", better in all 8 position groups (QB 3.70 vs 4.29)

Its forecast adjusts the projection for the games left (actual-to-date + model rate × games left) and feeds 30% of the grade.

## Run it locally

```bash
pip install -r requirements.txt
python -m giq_pipeline train                                  # ~20 s, writes dist/model_outputs.json
python -m giq_pipeline build --model-outputs dist/model_outputs.json
open dist/Gridiron_IQ_Dashboard.html
```

## Databricks (Free Edition works)

The bundle in `databricks.yml` creates the `gridiron-iq-refresh` job (daily 6:30 AM Central, plus every GitHub Actions run):

| Task | Output |
|---|---|
| `00_setup` | schema `workspace.gridiron_iq`, volumes `raw` and `exports` |
| `01_bronze_ingest` | `bronze_player_week`, `bronze_games`, `bronze_roster`, `bronze_players`, `bronze_snaps`, `bronze_pbp` |
| `02_silver_transform` | `silver_player_season`, `silver_team_games`, `silver_player_week_value` |
| `03_train_ros_model` | MLflow experiment run + Unity Catalog model `workspace.gridiron_iq.giq_ros_model` (alias `champion`), `gold_ros_predictions` |
| `04_gold_and_export` | `gold_player_grades`, `gold_team_standings`, `gold_team_power`, and `data.json` / `model_outputs.json` / dashboard HTML in the `exports` volume |

Example queries for Databricks SQL / AI/BI dashboards are in `databricks/sql/analytics.sql`.

**Connect it to GitHub Actions** (one time):

1. Sign up for [Databricks Free Edition](https://www.databricks.com/learn/free-edition).
2. In the workspace: profile icon → **Settings → Developer → Access tokens → Generate new token**.
3. In this repo: **Settings → Secrets and variables → Actions** → add `DATABRICKS_HOST` (your workspace URL, e.g. `https://dbc-xxxx.cloud.databricks.com`) and `DATABRICKS_TOKEN`.
4. **Actions → Refresh dashboard data → Run workflow.** The first run deploys the bundle and creates everything.

Without the secrets, the workflow runs the same model on GitHub's runner and skips Databricks.

To deploy by hand: `databricks bundle deploy -t prod && databricks bundle run giq_refresh -t prod`.

## Repo layout

```
giq_pipeline/        config · sources (nflverse download + cache) · season (player totals) · standings (SRS, seeds)
                     grading (radar, percentiles, grades, projections) · model (ROS model) · build (orchestrator)
                     lakehouse (Spark/Delta/MLflow layer the Databricks notebooks call)
databricks/          notebooks/ (job tasks) · sql/ (analytics queries) · requirements.txt
resources/           Databricks job definition
databricks.yml       Databricks Asset Bundle
seed/                original dataset (contracts, odds, legacy seasons, HS recruits) the pipeline builds on
template/            the dashboard with a data placeholder; each build embeds fresh data into it
tests/               test_lakehouse_local.py runs the whole Databricks flow on local Spark
.github/workflows/   refresh.yml: the 6-hour schedule
```
