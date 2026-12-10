"""Standings, SRS ratings and playoff seeds computed from nflverse game results."""
import numpy as np
import pandas as pd

from .config import team


def team_games(games, season):
    g = games[(games["season"] == season) & (games["game_type"] == "REG")].dropna(subset=["home_score", "away_score"])
    home = pd.DataFrame({"team": g["home_team"].map(team), "opp": g["away_team"].map(team), "pf": g["home_score"],
                         "pa": g["away_score"], "week": g["week"], "div_game": g["div_game"]})
    away = pd.DataFrame({"team": g["away_team"].map(team), "opp": g["home_team"].map(team), "pf": g["away_score"],
                         "pa": g["home_score"], "week": g["week"], "div_game": g["div_game"]})
    tg = pd.concat([home, away], ignore_index=True)
    tg["res"] = np.sign(tg["pf"] - tg["pa"])
    return tg


def srs(tg, iters=200):
    """Simple Rating System: rating = MOV + average opponent rating (iterated), plus O/D splits."""
    teams = sorted(tg["team"].unique())
    mov = tg.groupby("team").apply(lambda d: (d["pf"] - d["pa"]).mean(), include_groups=False)
    off = tg.groupby("team")["pf"].mean() - tg["pf"].mean()
    dfn = tg["pa"].mean() - tg.groupby("team")["pa"].mean()
    r, o, d = mov.copy(), off.copy(), dfn.copy()
    opps = tg.groupby("team")["opp"].apply(list)
    for _ in range(iters):
        r_new = mov + opps.map(lambda os_: np.mean([r[x] for x in os_]))
        o_new = off - opps.map(lambda os_: np.mean([d[x] for x in os_]))
        d_new = dfn - opps.map(lambda os_: np.mean([o[x] for x in os_]))
        r = r_new - r_new.mean()
        o, d = o_new - o_new.mean(), d_new - d_new.mean()
    return pd.DataFrame({"mov": mov, "srs": r, "osrs": o, "dsrs": d, "sos": r - mov}).reindex(teams)


def standings(games, season, base_rows):
    """Return updated copies of the dashboard's nfl_standings rows."""
    tg = team_games(games, season)
    if tg.empty:
        return base_rows, {}
    rec = tg.groupby("team").agg(w=("res", lambda s: int((s > 0).sum())), l=("res", lambda s: int((s < 0).sum())),
                                 t=("res", lambda s: int((s == 0).sum())), pf=("pf", "sum"), pa=("pa", "sum"))
    rec[["pf", "pa"]] = rec[["pf", "pa"]].astype(int)
    rec["gp"] = rec["w"] + rec["l"] + rec["t"]
    rec["pct"] = (rec["w"] + rec["t"] / 2) / rec["gp"].clip(lower=1)
    rec = rec.join(srs(tg))
    rows = [dict(r) for r in base_rows]
    meta = {r["abbr"]: r for r in rows}
    rec["conf"] = rec.index.map(lambda a: meta.get(a, {}).get("conf"))
    rec["div"] = rec.index.map(lambda a: meta.get(a, {}).get("div"))
    rec["pd"] = rec["pf"] - rec["pa"]

    # playoff seeds: division winners 1-4, then three wild cards (ties broken by win %, point differential)
    seeds = {}
    for conf, cdf in rec.groupby("conf"):
        cdf = cdf.sort_values(["pct", "pd"], ascending=False)
        winners = cdf.groupby("div").head(1)
        rest = cdf.drop(winners.index)
        order = list(winners.index) + list(rest.index)
        for i, a in enumerate(order):
            seeds[a] = i + 1
    for r in rows:
        a = r["abbr"]
        if a not in rec.index:
            continue
        x = rec.loc[a]
        s = seeds.get(a, 0)
        r.update({"w": int(x.w), "l": int(x.l), "t": int(x.t), "pf": int(x.pf), "pa": int(x.pa), "pd": int(x.pd),
                  "wl_pct": round(float(x.pct), 3), "mov": round(float(x.mov), 1), "sos": round(float(x.sos), 1),
                  "srs": round(float(x.srs), 1), "osrs": round(float(x.osrs), 1), "dsrs": round(float(x.dsrs), 1),
                  "playoff_seed": s})
        r["playoff_status"] = "Division Leader" if s <= 4 else ("Wild Card" if s <= 7 else "In the Hunt")
        r["marker"] = "*" if s <= 4 else ("+" if s <= 7 else "")
        r["tm"] = r["name"] + r["marker"]
    return rows, rec


def update_team_ratings(ratings, rec, games, season):
    """Refresh records and SRS on markets.team_ratings, and re-project wins with a simple SRS model."""
    if rec is None or len(rec) == 0:
        return ratings
    g = games[(games["season"] == season) & (games["game_type"] == "REG")]
    left = g[g["home_score"].isna()]
    remaining = pd.concat([left["home_team"], left["away_team"]]).map(team).value_counts()
    for k, t in ratings.items():
        if k not in rec.index:
            continue
        x = rec.loc[k]
        gp = max(int(x.gp), 1)
        t.update({"w": int(x.w), "l": int(x.l), "t": int(x.t),
                  "record": f"{int(x.w)}-{int(x.l)}" + (f"-{int(x.t)}" if x.t else ""),
                  "pf_pg": round(x.pf / gp, 1), "pa_pg": round(x.pa / gp, 1),
                  "srs": round(float(x.srs), 1), "osrs": round(float(x.osrs), 1), "dsrs": round(float(x.dsrs), 1)})
        n_left = int(remaining.get(k, 0))
        # ~ one point of SRS ≈ 3% win probability vs an average opponent
        p = 1 / (1 + np.exp(-float(x.srs) / 7.0))
        t["proj_w"] = round(int(x.w) + n_left * p, 1)
        t["proj_l"] = round(int(x.l) + n_left * (1 - p), 1)
    return ratings
