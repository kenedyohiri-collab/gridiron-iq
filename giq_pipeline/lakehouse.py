"""Databricks / Spark layer: bronze -> silver -> gold Delta tables, MLflow model, exports.

The notebooks in databricks/notebooks/ are thin wrappers around these functions, so the same
code can be tested with a local Spark session (fmt="parquet") before it runs on Databricks
(fmt="delta", Unity Catalog tables, UC Volume for files).
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import build, model, season, sources, standings
from .config import HISTORY_SEASONS, SEASON

PBP_COLS = ["game_id", "season", "season_type", "week", "posteam", "defteam", "play_type", "rush_attempt", "pass_attempt",
            "qb_dropback", "passer_player_id", "rusher_player_id", "receiver_player_id", "yards_gained", "epa", "wpa",
            "success", "air_yards", "yards_after_catch", "complete_pass", "interception", "sack", "touchdown", "down",
            "ydstogo", "yardline_100", "shotgun", "no_huddle"]


# ---------------------------------------------------------------------------- helpers
def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _spark_safe(pdf):
    """pandas -> something Spark's Arrow path accepts (no nested lists / mixed objects)."""
    out = pdf.copy()
    for c in out.columns:
        s = out[c]
        if s.dtype == object or str(s.dtype).startswith("string"):
            out[c] = s.map(lambda x: None if x is None or (isinstance(x, float) and np.isnan(x))
                           else (json.dumps(x) if isinstance(x, (list, dict, np.ndarray)) else str(x))).astype(object)
        elif str(s.dtype).startswith(("datetime", "date")):
            out[c] = pd.to_datetime(s, errors="coerce")
    out.columns = [str(c).replace(" ", "_").replace("/", "_").lower() for c in out.columns]
    return out


def save(spark, pdf, ns, name, fmt="delta", comment=None):
    pdf = _spark_safe(pdf)
    pdf["_ingested_at"] = _now()
    sdf = spark.createDataFrame(pdf)
    (sdf.write.mode("overwrite").option("overwriteSchema", "true").format(fmt).saveAsTable(f"{ns}.{name}"))
    if comment and fmt == "delta":
        spark.sql(f"COMMENT ON TABLE {ns}.{name} IS {json.dumps(comment)}")
    return sdf.count()


def read(spark, ns, name):
    return spark.table(f"{ns}.{name}").toPandas()


# ---------------------------------------------------------------------------- bronze
def ingest_bronze(spark, ns, raw_dir, season_=SEASON, history=HISTORY_SEASONS, fmt="delta", log=print):
    """Download nflverse files into raw_dir (a UC Volume on Databricks) and land them as bronze tables.
    If the workspace can't reach GitHub, files already uploaded to raw_dir are used instead."""
    os.makedirs(raw_dir, exist_ok=True)
    sources.CACHE = raw_dir
    counts = {}

    def grab(kind, s=None, **kw):
        try:
            return sources.load(kind, s, local_dir=None, **kw)
        except Exception as e:
            p = os.path.join(raw_dir, f"{kind}_{s or 'all'}.parquet")
            if os.path.exists(p):
                log(f"  {kind} {s}: download failed ({e.__class__.__name__}), using uploaded file")
                return pd.read_parquet(p, columns=kw.get("columns"))
            raise

    weekly = grab("weekly", season_)
    hist = pd.concat([grab("weekly", y, max_age=7 * 86400) for y in history], ignore_index=True)
    allw = pd.concat([hist, weekly], ignore_index=True)
    counts["bronze_player_week"] = save(spark, allw, ns, "bronze_player_week", fmt,
                                        "nflverse weekly player stats, all seasons (raw)")
    counts["bronze_games"] = save(spark, grab("games"), ns, "bronze_games", fmt, "nflverse schedule and results")
    counts["bronze_roster"] = save(spark, grab("roster", season_), ns, "bronze_roster", fmt, "nflverse season roster")
    counts["bronze_players"] = save(spark, grab("players", max_age=86400), ns, "bronze_players", fmt, "nflverse player bios")
    try:
        counts["bronze_snaps"] = save(spark, grab("snaps", season_), ns, "bronze_snaps", fmt, "PFR snap counts via nflverse")
    except Exception as e:
        log(f"  ! snaps: {e}")
    try:
        pbp = grab("pbp", season_)
        counts["bronze_pbp"] = save(spark, pbp[[c for c in PBP_COLS if c in pbp]], ns, "bronze_pbp", fmt,
                                    "nflverse play-by-play, current season (selected columns)")
    except Exception as e:
        log(f"  ! pbp: {e}")
    log("  bronze: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    return counts


# ---------------------------------------------------------------------------- silver
def build_silver(spark, ns, season_=SEASON, fmt="delta", log=print):
    w = read(spark, ns, "bronze_player_week")
    cur = w[w["season"] == season_]
    roster = read(spark, ns, "bronze_roster")
    players = read(spark, ns, "bronze_players")
    snaps = read(spark, ns, "bronze_snaps") if spark.catalog.tableExists(f"{ns}.bronze_snaps") else None
    pbp = read(spark, ns, "bronze_pbp") if spark.catalog.tableExists(f"{ns}.bronze_pbp") else None
    games = read(spark, ns, "bronze_games")
    for df in (cur, w):
        for c in df.columns:
            if c not in ("player_id", "player_name", "player_display_name", "position", "position_group",
                         "headshot_url", "season_type", "game_id", "team", "opponent_team", "fg_made_list",
                         "fg_missed_list", "fg_blocked_list", "fg_made_distance", "fg_missed_distance",
                         "fg_blocked_distance", "gwfg_distance", "_ingested_at"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("home_score", "away_score", "season", "week", "div_game"):
        games[c] = pd.to_numeric(games[c], errors="coerce")
    if snaps is not None:
        for c in ("week", "offense_snaps", "offense_pct", "defense_snaps", "defense_pct", "st_snaps", "st_pct"):
            snaps[c] = pd.to_numeric(snaps[c], errors="coerce")
    if pbp is not None:
        for c in ("week", "rush_attempt", "pass_attempt", "success", "epa"):
            pbp[c] = pd.to_numeric(pbp[c], errors="coerce")
    roster["week"] = pd.to_numeric(roster["week"], errors="coerce")

    S = season.player_season(cur, roster, players, snaps, pbp)
    n1 = save(spark, S.drop(columns=["birth_date"], errors="ignore"), ns, "silver_player_season", fmt,
              "One row per player: season-to-date totals, games/starts from snaps, success rates")
    tg = standings.team_games(games, season_)
    n2 = save(spark, tg, ns, "silver_team_games", fmt, "One row per team-game with points for/against")
    pw = model._prep(w)
    n3 = save(spark, pw[["season", "week", "player_id", "player_display_name", "team", "grp", "value"]], ns,
              "silver_player_week_value", fmt, "Weekly production score per player (PPR / IDP / kicker points)")
    log(f"  silver: player_season {n1:,} · team_games {n2:,} · player_week_value {n3:,}")
    return S


# ---------------------------------------------------------------------------- model (MLflow)
def train_and_register(spark, ns, registered_name=None, mlflow=None, fmt="delta", log=print):
    """Train the ROS model on bronze history; log to MLflow and register it (Unity Catalog if available)."""
    w = read(spark, ns, "bronze_player_week")
    for c in w.columns:
        if c not in ("player_id", "player_name", "player_display_name", "position", "position_group", "headshot_url",
                     "season_type", "game_id", "team", "opponent_team") and not c.startswith("fg_") and c != "_ingested_at":
            w[c] = pd.to_numeric(w[c], errors="coerce")
    cur_season = int(w["season"].max())
    hist, cur = w[w["season"] < cur_season], w[w["season"] == cur_season]
    m, metrics, params = model.train(hist)
    pred = model.predict_current(m, cur)
    run_id = None
    if mlflow is not None:
        import mlflow.sklearn  # noqa: F401
        from mlflow.models import infer_signature
        with mlflow.start_run(run_name=f"ros_model_{cur_season}_wk{int(cur['week'].max())}") as run:
            mlflow.log_params({**params, "train_seasons": f"{int(hist['season'].min())}-{int(hist['season'].max())}",
                               "features": ",".join(model.FEATURES)})
            mlflow.log_metrics({"mae_model": metrics["mae_model"], "mae_baseline": metrics["mae_baseline_to_date"],
                                "improvement_pct": 100 * (1 - metrics["mae_model"] / metrics["mae_baseline_to_date"]),
                                "rows_train": metrics["rows_train"]})
            for g, d in metrics["by_group"].items():
                mlflow.log_metric(f"mae_{g.replace('/', '_')}", d["mae_model"])
            sample = model.build_training(hist[hist["season"] == hist["season"].max()]).head(200)[model.FEATURES]
            kw = dict(signature=infer_signature(sample, m.predict(sample)), input_example=sample.head(3),
                      registered_model_name=registered_name, serialization_format="cloudpickle")
            try:  # MLflow 3 names artifacts with `name`; MLflow 2 uses `artifact_path`
                mlflow.sklearn.log_model(m, name="model", **kw)
            except TypeError:
                mlflow.sklearn.log_model(m, artifact_path="model", **kw)
            mlflow.log_dict(metrics, "metrics.json")
            run_id = run.info.run_id
        if registered_name:
            _promote(mlflow, registered_name, metrics["mae_model"], log)
    save(spark, pred, ns, "gold_ros_predictions", fmt,
         "Model-predicted rest-of-season production per game, per player")
    log(f"  model: MAE {metrics['mae_model']:.3f} vs baseline {metrics['mae_baseline_to_date']:.3f} · run {run_id}")
    return m, metrics, pred, run_id


def _promote(mlflow, name, mae, log=print):
    """Point the 'champion' alias at the newest version unless the current champion is clearly better."""
    from mlflow import MlflowClient
    c = MlflowClient()
    versions = sorted(c.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    if not versions:
        return
    newest = versions[-1]
    try:
        champ = c.get_model_version_by_alias(name, "champion")
        champ_mae = c.get_run(champ.run_id).data.metrics.get("mae_model", 1e9)
    except Exception:
        champ, champ_mae = None, 1e9
    if champ is None or mae <= champ_mae * 1.02:  # new season data makes small regressions expected
        c.set_registered_model_alias(name, "champion", newest.version)
        log(f"  champion -> v{newest.version}")
    else:
        log(f"  kept champion v{champ.version} (MAE {champ_mae:.3f} < {mae:.3f})")


# ---------------------------------------------------------------------------- gold + exports
def build_gold(spark, ns, raw_dir, export_dir, predictions=None, season_=SEASON, fmt="delta", data_url="", log=print):
    """Run the full dashboard build against the lakehouse files and publish gold tables + exports."""
    os.makedirs(export_dir, exist_ok=True)
    if predictions is None:
        predictions = read(spark, ns, "gold_ros_predictions")
    mo_path = os.path.join(export_dir, "model_outputs.json")
    with open(mo_path, "w") as f:
        json.dump({"meta": {"source": "databricks", "generated_at": _now().isoformat() + "Z"},
                   "players": predictions.to_dict("records")}, f, default=build._json_default)
    if data_url:
        os.environ["GIQ_DATA_URL"] = data_url
    D = build.run(out_dir=export_dir, season=season_, model_outputs=mo_path, local_dir=raw_dir, log=log)

    rows = []
    for p in D["nfl_players"]:
        if not isinstance(p.get("headline"), list):
            continue
        ap = p.get("ai_projection") or {}
        rows.append({"id": p["id"], "name": p["name"], "team": p.get("team"), "pos": p.get("pos"),
                     "pos_group": p.get("pos_group"), "roster_status": p.get("roster_status"), "age": p.get("age"),
                     "g": p.get("g"), "gs": p.get("gs"), "ai_grade": p.get("ai_grade"), "tier": p.get("tier"),
                     "pos_rank": p.get("pos_rank"), "value_score": p.get("primary_metric"),
                     "ros_per_game": ap.get("ros_per_game"), "to_date_per_game": ap.get("to_date_per_game"),
                     "trend": ap.get("trend"), "headline": json.dumps(p.get("headline")),
                     "proj_17g": json.dumps(p.get("proj_17g"))})
    save(spark, pd.DataFrame(rows), ns, "gold_player_grades", fmt, "Dashboard-ready grades, tiers, ranks and projections")
    save(spark, pd.DataFrame(D["nfl_standings"]).drop(columns=["eras"], errors="ignore"), ns, "gold_team_standings", fmt,
         "Standings with SRS, O/D SRS, SOS and playoff seeds")
    tr = D.get("markets", {}).get("team_ratings", {})
    if tr:
        save(spark, pd.DataFrame(list(tr.values())), ns, "gold_team_power", fmt, "Team power ratings and projected wins")
    log(f"  gold: player_grades {len(rows):,} · exports in {export_dir}")
    return D
