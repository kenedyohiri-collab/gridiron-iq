"""Radar metrics, percentiles, composite AI grades, tiers, headlines and 17-game projections.

Grade method (transparent and reproducible):
  1. Each position group has a weighted set of efficiency + volume metrics (FEATURES).
  2. Metrics are z-scored within the group, combined, then shrunk toward average by sample size,
     so a 2-game hot streak can't outrank a full season.
  3. The composite is ranked within the group and mapped onto the dashboard's existing grade
     scale (quantile mapping), so tiers and colors keep meaning the same thing.
  4. If a model projection is supplied (model.py / Databricks), it is blended in.
"""
import numpy as np
import pandas as pd

from .config import HEADLINE, PROJ, RADAR, TIERS, layout
from .season import derive


def _f(x):
    try:
        x = float(x)
        return 0.0 if np.isnan(x) else x
    except Exception:
        return 0.0


def stat_view(r):
    """Flatten one season row into the names used by radar / headline / projection labels."""
    d = derive(r)
    g = d["g"]
    v = dict(d)
    v.update({
        "pass_yds": _f(r.get("passing_yards")), "cmp": _f(r.get("completions")), "att": _f(r.get("attempts")),
        "pass_td": _f(r.get("passing_tds")), "int": _f(r.get("passing_interceptions")),
        "air": _f(r.get("passing_air_yards")), "cpoe": _f(r.get("cpoe")),
        "rush_yds": _f(r.get("rushing_yards")), "car": _f(r.get("carries")), "rush_td": _f(r.get("rushing_tds")),
        "rec_yds": _f(r.get("receiving_yards")), "rec": _f(r.get("receptions")), "tgt": _f(r.get("targets")),
        "rec_td": _f(r.get("receiving_tds")), "rec_1d": _f(r.get("receiving_first_downs")),
        "rush_1d": _f(r.get("rushing_first_downs")), "rush_succ": _f(r.get("rush_succ")),
        "sk": _f(r.get("def_sacks")), "tfl": _f(r.get("def_tackles_for_loss")), "qbh": _f(r.get("def_qb_hits")),
        "pd": _f(r.get("def_pass_defended")), "dint": _f(r.get("def_interceptions")), "ff": _f(r.get("def_fumbles_forced")),
        "fgm": _f(r.get("fg_made")), "fga": _f(r.get("fg_att")), "xpm": _f(r.get("pat_made")), "xpa": _f(r.get("pat_att")),
        "rush_epa": _f(r.get("rushing_epa")), "rec_epa": _f(r.get("receiving_epa")), "pass_epa": _f(r.get("passing_epa")),
        "wopr": _f(r.get("wopr")), "tshare": _f(r.get("target_share")),
    })
    v["fg_pct"] = 100 * v["fgm"] / v["fga"] if v["fga"] else 0
    v["xp_pct"] = 100 * v["xpm"] / v["xpa"] if v["xpa"] else 0
    v["k_pts"] = d["pts_k"]
    v["ball_sec"] = max(0.0, min(100.0, 100 - 100 * (v["int"] + d["fum_lost"]) / max(v["att"] / 20, 1)))
    v["dual"] = v["rush_yds"] + 22.5 * v["rush_td"]
    v["rec_threat"] = v["rec_yds"] + 5 * v["rec"]
    v["g"] = g
    return v


RADAR_FN = {
    "Receiving Yds": lambda v: v["rec_yds"], "Receptions": lambda v: v["rec"], "Rec TDs": lambda v: v["rec_td"],
    "Yds / Target": lambda v: round(v["ypt"], 1), "Catch %": lambda v: round(v["catch_pct"], 1),
    "1st Down Rate": lambda v: v["rec_1d"],
    "Scrimmage Yds": lambda v: v["scrim"], "Total TDs": lambda v: v["rrtd"], "Yds / Carry": lambda v: round(v["ypc"], 1),
    "Success %": lambda v: round(v["rush_succ"], 1), "Receiving Threat": lambda v: v["rec_threat"],
    "1st Downs": lambda v: v["fd"],
    "Pass Yards": lambda v: v["pass_yds"], "Completion %": lambda v: round(v["cmp_pct"], 1), "CPOE": lambda v: round(v["cpoe"], 1),
    "Air Yds/Att": lambda v: round(v["iay_pa"], 1), "Ball Security": lambda v: round(v["ball_sec"], 1),
    "Dual-Threat": lambda v: round(v["dual"], 1),
    "Total Points": lambda v: v["k_pts"], "Pts / Game": lambda v: round(v["k_pts"] / v["g"], 1), "FG Made": lambda v: v["fgm"],
    "FG %": lambda v: round(v["fg_pct"], 1), "PAT Made": lambda v: v["xpm"], "PAT %": lambda v: round(v["xp_pct"], 1),
    "Total Tackles": lambda v: v["tackles"], "Sacks": lambda v: v["sk"], "TFL": lambda v: v["tfl"], "QB Hits": lambda v: v["qbh"],
    "Pass Defended": lambda v: v["pd"], "Turnovers (INT+FF)": lambda v: v["dint"] + v["ff"],
}


def _n(x, dec=0):
    return f"{x:,.{dec}f}" if dec else f"{round(x):,}"


def _half(x):
    return f"{x:.1f}" if x % 1 else f"{int(x)}"


HEADLINE_FN = {
    "Rec Yds": lambda v: _n(v["rec_yds"]), "Rec": lambda v: _n(v["rec"]), "Rec TD": lambda v: _n(v["rec_td"]),
    "Y/R": lambda v: _n(v["ypr"], 1), "Scrim Yds": lambda v: _n(v["scrim"]), "Rush Yds": lambda v: _n(v["rush_yds"]),
    "Total TD": lambda v: _n(v["rrtd"]), "Y/A": lambda v: _n(v["ypc"], 1),
    "Pass Yds": lambda v: _n(v["pass_yds"]), "Cmp%": lambda v: _n(v["cmp_pct"], 1) + "%",
    "TD-INT": lambda v: f"{int(v['pass_td'])}-{int(v['int'])}", "EPA/Play": lambda v: f"{v['epa_db']:+.2f}",
    "Points": lambda v: _n(v["k_pts"]), "Pts/G": lambda v: _n(v["k_pts"] / v["g"], 1),
    "FGM/A": lambda v: f"{int(v['fgm'])}/{int(v['fga'])}", "XPM/A": lambda v: f"{int(v['xpm'])}/{int(v['xpa'])}",
    "Tackles": lambda v: _n(v["tackles"]), "Sacks": lambda v: _half(v["sk"]),
    "TFL / QBH": lambda v: f"{_half(v['tfl'])} / {int(v['qbh'])}", "INT / PD": lambda v: f"{int(v['dint'])} / {int(v['pd'])}",
}

PROJ_FN = {
    "Rec Yds": lambda v: v["rec_yds"], "Receptions": lambda v: v["rec"], "Targets": lambda v: v["tgt"],
    "Rec TDs": lambda v: v["rec_td"], "1st Downs": lambda v: v["fd"], "Scrimmage Yds": lambda v: v["scrim"],
    "Rush Yds": lambda v: v["rush_yds"], "Total TDs": lambda v: v["rrtd"], "Touches": lambda v: v["touch"],
    "Pass Yds": lambda v: v["pass_yds"], "Completions": lambda v: v["cmp"], "Attempts": lambda v: v["att"],
    "Air Yards": lambda v: v["air"], "Pass TDs": lambda v: v["pass_td"],
    "Total Points": lambda v: v["k_pts"], "FG Made": lambda v: v["fgm"], "FG Attempts": lambda v: v["fga"], "XP Made": lambda v: v["xpm"],
    "Total Tackles": lambda v: v["tackles"], "Solo Tackles": lambda v: v["solo"], "Sacks": lambda v: v["sk"],
    "TFL": lambda v: v["tfl"], "QB Hits": lambda v: v["qbh"], "Pass Defended": lambda v: v["pd"],
}
FRACTIONAL_PROJ = {"Sacks", "TFL", "QB Hits", "Pass Defended", "Total TDs"}

# (feature fn, weight) per group; per-game or rate metrics so volume is handled by the shrink step
FEATURES = {
    "QB": [(lambda v: v["epa_db"], .35), (lambda v: v["cpoe"], .2), (lambda v: v["ypa_pass"], .15),
           (lambda v: v["pass_td"] / max(v["att"], 1), .1), (lambda v: -v["int"] / max(v["att"], 1), .1),
           (lambda v: v["dual"] / v["g"], .1)],
    "RB": [(lambda v: (v["rush_epa"] + v["rec_epa"]) / max(v["touch"], 1), .25), (lambda v: v["scrim"] / v["g"], .3),
           (lambda v: v["rrtd"] / v["g"], .15), (lambda v: v["ypc"], .1), (lambda v: v["rush_succ"], .1),
           (lambda v: v["rec_yds"] / v["g"], .1)],
    "WR": [(lambda v: v["rec_epa"] / max(v["tgt"], 1), .25), (lambda v: v["rec_yds"] / v["g"], .35),
           (lambda v: v["wopr"], .2), (lambda v: v["rec_td"] / v["g"], .1), (lambda v: v["catch_pct"], .1)],
    "DL/EDGE": [(lambda v: v["sk"] / v["g"], .35), (lambda v: v["qbh"] / v["g"], .2), (lambda v: v["tfl"] / v["g"], .2),
                (lambda v: v["tackles"] / v["g"], .1), (lambda v: v["ff"] / v["g"], .15)],
    "LB": [(lambda v: v["tackles"] / v["g"], .35), (lambda v: v["tfl"] / v["g"], .2), (lambda v: v["sk"] / v["g"], .15),
           (lambda v: v["pd"] / v["g"], .1), (lambda v: (v["dint"] + v["ff"]) / v["g"], .2)],
    "DB": [(lambda v: v["pd"] / v["g"], .35), (lambda v: v["dint"] / v["g"], .25), (lambda v: v["tackles"] / v["g"], .2),
           (lambda v: v["ff"] / v["g"], .1), (lambda v: v["tfl"] / v["g"], .1)],
    "K/ST": [(lambda v: v["fg_pct"], .35), (lambda v: v["k_pts"] / v["g"], .35), (lambda v: v["fgm"], .15),
             (lambda v: v["xp_pct"], .15)],
}
FEATURES["TE"] = FEATURES["WR"]
VOLUME = {  # sample size used for shrinkage, and the "half-weight" point
    "QB": (lambda v: v["att"] + v["car"], 260), "RB": (lambda v: v["touch"], 60), "WR": (lambda v: v["tgt"], 30),
    "TE": (lambda v: v["tgt"], 25), "DL/EDGE": (lambda v: v["g"] * 8, 40), "LB": (lambda v: v["tackles"] + v["g"] * 3, 40),
    "DB": (lambda v: v["tackles"] + v["pd"] * 3 + v["g"] * 3, 40), "K/ST": (lambda v: v["fga"] + v["xpa"], 12),
}


def value_score(v, group):
    """A single production number per player (drives the AI Lab 'top performers' sort)."""
    if group in ("QB", "RB", "WR", "TE"):
        return round(v["pass_yds"] + v["scrim"] + 20 * (v["pass_td"] + v["rrtd"]) - 45 * v["int"], 1)
    if group == "K/ST":
        return v["k_pts"]
    return round(v["tackles"] + 8 * v["sk"] + 3 * v["qbh"] + 4 * v["tfl"] + 3 * v["pd"] + 10 * (v["dint"] + v["ff"]), 1)


def tier(grade):
    for cut, name in TIERS:
        if grade >= cut:
            return name
    return TIERS[-1][1]


def pct_rank(series):
    return (series.rank(pct=True, method="average") * 100).clip(1, 99).round().astype(int)


def grade_group(rows, group, scale, model_pred=None):
    """rows: list of (key, view). scale: sorted grades from the seed for this group.
    Returns {key: (grade, composite)}."""
    feats = FEATURES.get(group)
    if not feats or not rows:
        return {}
    keys = [k for k, _ in rows]
    X = pd.DataFrame([[fn(v) for fn, _ in feats] for _, v in rows], index=keys)
    z = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    comp = (z * [w for _, w in feats]).sum(axis=1)
    volf, half = VOLUME[group]
    vol = pd.Series([volf(v) for _, v in rows], index=keys)
    comp = comp * (vol / (vol + half))
    if model_pred:
        mp = pd.Series({k: model_pred.get(k) for k in keys}, dtype=float)
        if mp.notna().sum() > 5:
            mz = (mp - mp.mean()) / (mp.std(ddof=0) or 1)
            comp = comp.where(mp.isna(), 0.7 * comp + 0.3 * mz * comp.std(ddof=0))
    q = comp.rank(pct=True, method="average").clip(0, 1)
    sc = np.asarray(sorted(scale)) if len(scale) else np.linspace(55, 97, 50)
    grades = np.interp(q, np.linspace(0, 1, len(sc)), sc)
    return {k: (int(round(g)), float(c)) for k, g, c in zip(keys, grades, comp)}


def card_fields(v, group, pace_adj=1.0):
    """radar_labels, radar_raw, headline, proj_17g, primary_metric for one player."""
    lay = layout(group)
    labels = RADAR[lay]
    raw = [RADAR_FN[l](v) for l in labels]
    head = [{"label": l, "val": HEADLINE_FN[l](v)} for l in HEADLINE[lay]]
    proj = {}
    for k in PROJ[lay]:
        done = PROJ_FN[k](v)
        left = max(17 - v["g"], 0)
        x = done + done / v["g"] * left * pace_adj  # actual so far + model-adjusted rate for games left
        proj[k] = round(x, 1) if k in FRACTIONAL_PROJ else int(round(x))
    return labels, raw, head, proj, value_score(v, group)
