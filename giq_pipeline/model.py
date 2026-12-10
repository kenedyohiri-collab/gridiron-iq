"""Rest-of-season (ROS) production model.

Question it answers: given what a player has done through week W, what will he produce per game
for the rest of the season? Trained on every (player, season, cutoff week) from past seasons,
so it learns how much early-season numbers regress and how usage predicts output.

Production unit by position: PPR fantasy points (QB/RB/WR/TE), an IDP-style impact score
(DL/LB/DB), kicker points (K). Plain pandas + scikit-learn, so it runs locally, in GitHub
Actions, or inside Databricks (where the notebook adds MLflow tracking and registry).
"""
import numpy as np
import pandas as pd

from .config import DEF_GROUPS, POS_GROUP

GROUPS = ["QB", "RB", "WR", "TE", "DL/EDGE", "LB", "DB", "K/ST"]
CUTOFFS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
FEATURES = ["g", "val_pg", "val_last3", "tgt_pg", "car_pg", "att_pg", "yds_pg", "td_pg", "epa_pp",
            "tackles_pg", "pressure_pg", "week"] + [f"grp_{g}" for g in GROUPS]


def weekly_value(w):
    """Production per player-week."""
    grp = w["position"].map(POS_GROUP)
    tack = w[["def_tackles_solo", "def_tackle_assists", "def_tackles_with_assist"]].fillna(0).sum(axis=1)
    idp = (tack + 4 * w["def_sacks"].fillna(0) + 2 * w["def_qb_hits"].fillna(0) + 2 * w["def_tackles_for_loss"].fillna(0)
           + 3 * w["def_pass_defended"].fillna(0) + 6 * (w["def_interceptions"].fillna(0) + w["def_fumbles_forced"].fillna(0)))
    kpts = 3 * w["fg_made"].fillna(0) + w["pat_made"].fillna(0)
    ppr = w["fantasy_points_ppr"].fillna(0)
    return np.where(grp.isin(DEF_GROUPS), idp, np.where(grp.eq("K/ST"), kpts, ppr)), grp, tack


def _prep(weekly):
    w = weekly[(weekly["season_type"] == "REG")].copy()
    w["value"], w["grp"], w["tack"] = weekly_value(w)
    w = w[w["grp"].isin(GROUPS)]
    num = ["targets", "carries", "attempts", "passing_yards", "rushing_yards", "receiving_yards", "passing_tds",
           "rushing_tds", "receiving_tds", "passing_epa", "rushing_epa", "receiving_epa", "sacks_suffered",
           "def_sacks", "def_qb_hits", "def_tackles_for_loss"]
    for c in num:
        w[c] = w[c].fillna(0) if c in w else 0
    return w


def _features(upto):
    """Aggregate weeks <= cutoff into one feature row per player-season."""
    g = upto.groupby(["season", "player_id"])
    f = pd.DataFrame({
        "g": g["week"].nunique(),
        "val_pg": g["value"].mean(),
        "tgt_pg": g["targets"].mean(), "car_pg": g["carries"].mean(), "att_pg": g["attempts"].mean(),
        "yds_pg": g[["passing_yards", "rushing_yards", "receiving_yards"]].sum().sum(axis=1) / g["week"].nunique(),
        "td_pg": g[["passing_tds", "rushing_tds", "receiving_tds"]].sum().sum(axis=1) / g["week"].nunique(),
        "tackles_pg": g["tack"].mean(),
        "pressure_pg": (g["def_sacks"].sum() + g["def_qb_hits"].sum() + g["def_tackles_for_loss"].sum()) / g["week"].nunique(),
        "grp": g["grp"].last(),
    })
    plays = g[["attempts", "carries", "targets", "sacks_suffered"]].sum().sum(axis=1).clip(lower=1)
    f["epa_pp"] = g[["passing_epa", "rushing_epa", "receiving_epa"]].sum().sum(axis=1) / plays
    last3 = upto.sort_values("week").groupby(["season", "player_id"]).tail(3).groupby(["season", "player_id"])["value"].mean()
    f["val_last3"] = last3
    for gr in GROUPS:
        f[f"grp_{gr}"] = (f["grp"] == gr).astype(int)
    return f


def build_training(history):
    w = _prep(history)
    frames = []
    for cut in CUTOFFS:
        upto, after = w[w["week"] <= cut], w[w["week"] > cut]
        f = _features(upto)
        f["week"] = cut
        tgt = after.groupby(["season", "player_id"]).agg(ros_pg=("value", "mean"), ros_g=("week", "nunique"))
        f = f.join(tgt, how="inner")
        frames.append(f[(f["g"] >= 2) & (f["ros_g"] >= 3)])
    return pd.concat(frames).reset_index()


def train(history, holdout_season=None):
    """Fit the model; returns (model, metrics). Holdout = latest history season by default."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error

    data = build_training(history)
    holdout_season = holdout_season or int(data["season"].max())
    tr, te = data[data["season"] != holdout_season], data[data["season"] == holdout_season]
    params = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
    m = HistGradientBoostingRegressor(**params, random_state=7)
    m.fit(tr[FEATURES], tr["ros_pg"], sample_weight=tr["ros_g"])
    pred = m.predict(te[FEATURES])
    metrics = {"rows_train": int(len(tr)), "rows_holdout": int(len(te)), "holdout_season": holdout_season,
               "mae_model": float(mean_absolute_error(te["ros_pg"], pred)),
               "mae_baseline_to_date": float(mean_absolute_error(te["ros_pg"], te["val_pg"]))}
    by = {}
    for gr in GROUPS:
        t = te[te["grp"] == gr]
        if len(t) > 20:
            by[gr] = {"mae_model": float(mean_absolute_error(t["ros_pg"], m.predict(t[FEATURES]))),
                      "mae_baseline": float(mean_absolute_error(t["ros_pg"], t["val_pg"]))}
    metrics["by_group"] = by
    # refit on everything for production
    final = HistGradientBoostingRegressor(**params, random_state=7)
    final.fit(data[FEATURES], data["ros_pg"], sample_weight=data["ros_g"])
    return final, metrics, params


def predict_current(model, weekly):
    """ROS production per game for every player in the current season, at the latest week."""
    w = _prep(weekly)
    if w.empty:
        return pd.DataFrame()
    cut = int(w["week"].max())
    f = _features(w)
    f["week"] = cut
    f = f[f["g"] >= 1].reset_index()
    f["ros_pg_pred"] = model.predict(f[FEATURES])
    f["pace_adj"] = (f["ros_pg_pred"] / f["val_pg"].where(f["val_pg"] > 0.5)).clip(0.7, 1.3).fillna(1.0)
    return f[["player_id", "grp", "g", "val_pg", "ros_pg_pred", "pace_adj"]]


def save(model, path):
    import joblib
    joblib.dump(model, path)


def load(path):
    import joblib
    return joblib.load(path)
