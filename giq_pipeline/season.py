"""Season-to-date player totals from nflverse weekly stats, snaps and play-by-play."""
import re
import unicodedata

import numpy as np
import pandas as pd

from .config import POS_GROUP, team

SUM_COLS = [
    "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
    "sack_fumbles_lost", "passing_air_yards", "passing_yards_after_catch", "passing_first_downs", "passing_epa",
    "carries", "rushing_yards", "rushing_tds", "rushing_fumbles", "rushing_fumbles_lost", "rushing_first_downs",
    "rushing_epa", "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_fumbles",
    "receiving_fumbles_lost", "receiving_air_yards", "receiving_yards_after_catch", "receiving_first_downs",
    "receiving_epa", "passing_2pt_conversions", "rushing_2pt_conversions", "receiving_2pt_conversions",
    "special_teams_tds", "def_tackles_solo", "def_tackles_with_assist", "def_tackle_assists", "def_tackles_for_loss",
    "def_fumbles_forced", "def_sacks", "def_qb_hits", "def_interceptions", "def_interception_yards",
    "def_pass_defended", "def_tds", "def_safeties", "fumble_recovery_opp", "fumble_recovery_yards_opp",
    "fumble_recovery_tds", "fg_made", "fg_att", "pat_made", "pat_att", "fumbles_total",
    "punt_returns", "kickoff_returns", "fantasy_points", "fantasy_points_ppr",
]


def nkey(name):
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"['.`’]", "", s)  # Ja'Marr -> jamarr, C.J. -> cj
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _age(birth, today):
    try:
        b = pd.Timestamp(birth)
        return int(today.year - b.year - ((today.month, today.day) < (b.month, b.day)))
    except Exception:
        return None


def player_season(weekly, roster=None, players=None, snaps=None, pbp=None, today=None):
    """One row per player with season totals and the fields the dashboard needs."""
    w = weekly[weekly["season_type"] == "REG"].copy()
    for c in SUM_COLS:
        if c not in w:
            w[c] = 0
    w[SUM_COLS] = w[SUM_COLS].fillna(0)
    w = w.sort_values("week")
    agg = w.groupby("player_id")[SUM_COLS].sum()
    last = w.groupby("player_id").tail(1).set_index("player_id")
    agg["name"] = last["player_display_name"]
    agg["team"] = last["team"].map(team)
    agg["position"] = last["position"]
    agg["headshot"] = last["headshot_url"]
    agg["g_stats"] = w.groupby("player_id")["week"].nunique()
    agg["last_week"] = last["week"]
    # attempt-weighted CPOE
    cp = w[w["attempts"] > 0]
    if "passing_cpoe" in cp:
        cp = cp.assign(_x=cp["passing_cpoe"].fillna(0) * cp["attempts"])
        agg["cpoe"] = (cp.groupby("player_id")["_x"].sum() / cp.groupby("player_id")["attempts"].sum()).round(1)
    # share metrics: mean of weekly values over games with a target
    for c in ("target_share", "air_yards_share", "wopr"):
        if c in w:
            agg[c] = w[w["targets"] > 0].groupby("player_id")[c].mean()
    agg = agg.reset_index()

    # bio + roster status (roster wins for team, since trades show there first)
    if roster is not None and len(roster):
        r = roster.sort_values("week").groupby("gsis_id").tail(1).set_index("gsis_id")
        agg["roster_status"] = agg["player_id"].map(r["status"])
        agg["roster_team"] = agg["player_id"].map(r["team"]).map(team)
        agg["jersey"] = agg["player_id"].map(r["jersey_number"])
        agg["college"] = agg["player_id"].map(r["college"])
        agg["ht"] = agg["player_id"].map(r["height"])
        agg["wt"] = agg["player_id"].map(r["weight"])
        agg["exp"] = agg["player_id"].map(r["years_exp"])
        agg["birth_date"] = agg["player_id"].map(r["birth_date"])
        agg["pfr_id"] = agg["player_id"].map(r["pfr_id"])
        agg["espn_id"] = agg["player_id"].map(r["espn_id"])
        agg["roster_pos"] = agg["player_id"].map(r["position"])
        agg["team"] = agg["roster_team"].where(agg["roster_status"].eq("ACT") & agg["roster_team"].notna(), agg["team"])
    if players is not None and len(players):
        pl = players.drop_duplicates("gsis_id").set_index("gsis_id")
        bd = agg["player_id"].map(pl["birth_date"])
        agg["birth_date"] = agg.get("birth_date", bd).fillna(bd) if "birth_date" in agg else bd
        if "pfr_id" not in agg:
            agg["pfr_id"] = agg["player_id"].map(pl["pfr_id"])
    today = today or pd.Timestamp.today()
    agg["age"] = agg.get("birth_date", pd.Series([None] * len(agg))).map(lambda b: _age(b, today))

    # games / starts from snap counts (covers players with no box-score stats, e.g. O-line)
    agg["g"], agg["gs"] = agg["g_stats"], np.nan
    if snaps is not None and len(snaps) and "pfr_id" in agg:
        s = snaps[snaps["game_type"] == "REG"].copy()
        s["played"] = (s[["offense_snaps", "defense_snaps", "st_snaps"]].fillna(0).sum(axis=1) > 0)
        s["started"] = (s[["offense_pct", "defense_pct"]].fillna(0).max(axis=1) >= 0.5)
        sg = s.groupby("pfr_player_id").agg(g_snap=("played", "sum"), gs=("started", "sum"),
                                            off_snaps=("offense_snaps", "sum"), def_snaps=("defense_snaps", "sum"))
        agg = agg.merge(sg, left_on="pfr_id", right_index=True, how="left", suffixes=("", "_s"))
        agg["g"] = np.fmax(agg["g_stats"], agg["g_snap"].fillna(0)).astype(int)
        agg["gs"] = agg["gs_s"] if "gs_s" in agg else agg["gs"]

    # success rates from play-by-play
    if pbp is not None and len(pbp):
        p = pbp[pbp["season_type"] == "REG"]
        ru = p[p["rush_attempt"] == 1].groupby("rusher_player_id")["success"].mean()
        re_ = p[(p["pass_attempt"] == 1) & p["receiver_player_id"].notna()].groupby("receiver_player_id")["success"].mean()
        agg["rush_succ"] = (agg["player_id"].map(ru) * 100).round(1)
        agg["rec_succ"] = (agg["player_id"].map(re_) * 100).round(1)

    pos = agg.get("roster_pos", agg["position"]).fillna(agg["position"])
    agg["pos"] = pos
    agg["pos_group"] = pos.map(POS_GROUP).fillna(agg["position"].map(POS_GROUP))
    agg["nkey"] = agg["name"].map(nkey)
    return agg


def derive(r):
    """Common derived numbers for one season row (a dict or Series)."""
    g = max(float(r.get("g") or 0), 1.0)
    att, cmp_ = float(r.get("attempts") or 0), float(r.get("completions") or 0)
    car, tgt, rec = float(r.get("carries") or 0), float(r.get("targets") or 0), float(r.get("receptions") or 0)
    pyd, ryd, cyd = float(r.get("passing_yards") or 0), float(r.get("rushing_yards") or 0), float(r.get("receiving_yards") or 0)
    sk = float(r.get("sacks_suffered") or 0)
    solo = float(r.get("def_tackles_solo") or 0)
    ast = float(r.get("def_tackle_assists") or 0) + float(r.get("def_tackles_with_assist") or 0)
    tack = solo + ast
    d = {
        "g": g, "cmp_pct": 100 * cmp_ / att if att else 0, "ypa_pass": pyd / att if att else 0,
        "epa_db": float(r.get("passing_epa") or 0) / (att + sk) if att + sk else 0,
        "iay_pa": float(r.get("passing_air_yards") or 0) / att if att else 0,
        "ypc": ryd / car if car else 0, "ypt": cyd / tgt if tgt else 0, "ypr": cyd / rec if rec else 0,
        "catch_pct": 100 * rec / tgt if tgt else 0, "scrim": ryd + cyd, "touch": car + rec,
        "rrtd": float(r.get("rushing_tds") or 0) + float(r.get("receiving_tds") or 0),
        "tackles": tack, "solo": solo, "ast": ast, "fum_lost": float(r.get("rushing_fumbles_lost") or 0) + float(r.get("receiving_fumbles_lost") or 0)
        + float(r.get("sack_fumbles_lost") or 0),
        "fd": float(r.get("rushing_first_downs") or 0) + float(r.get("receiving_first_downs") or 0),
    }
    d["pts_k"] = 3 * float(r.get("fg_made") or 0) + float(r.get("pat_made") or 0)
    tds = d["rrtd"] + float(r.get("special_teams_tds") or 0) + float(r.get("def_tds") or 0)
    two = float(r.get("rushing_2pt_conversions") or 0) + float(r.get("receiving_2pt_conversions") or 0)
    d["two"] = two
    d["pts"] = d["pts_k"] + 6 * tds + 2 * two
    d["all_td"] = tds
    return d
