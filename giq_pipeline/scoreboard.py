"""Scores, schedule and game lines from nflverse, in the shapes the dashboard's scoreboard and
Odds & Markets pages read (live_scoreboard.week_finals / next_week_schedule, markets.games).

Game ids are ESPN's, so the in-browser live layer (ESPN scoreboard + Polymarket) merges on top cleanly.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .config import team

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    ET = timezone(timedelta(hours=-5))


def _kick(r):
    """gameday + gametime (Eastern) -> (UTC iso string, 'MM/DD - h:mm PM EST')."""
    try:
        dt = datetime.strptime(f"{r['gameday']} {r['gametime'] or '13:00'}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
        utc = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        tz = dt.tzname() or "ET"
        return utc, dt.strftime("%-m/%-d - %-I:%M %p ") + tz
    except Exception:
        return None, str(r.get("gameday") or "")


def _rec(w, l, t):
    return f"{w}-{l}" + (f"-{t}" if t else "")


def _ml_prob(ml):
    try:
        ml = float(ml)
    except Exception:
        return None
    if np.isnan(ml):
        return None
    return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)


def _american(p):
    p = min(max(p, 0.01), 0.99)
    return f"-{round(100 * p / (1 - p))}" if p >= 0.5 else f"+{round(100 * (1 - p) / p)}"


def _leaders(weekly, game_id):
    w = weekly[weekly["game_id"] == game_id]
    out = []
    for tm, tw in w.groupby("team"):
        picks = []
        qb = tw[tw["attempts"] > 0].sort_values("passing_yards", ascending=False).head(1)
        rb = tw[tw["carries"] > 0].sort_values("rushing_yards", ascending=False).head(1)
        wr = tw[tw["targets"] > 0].sort_values("receiving_yards", ascending=False).head(1)
        for kind, df in (("pass", qb), ("rush", rb), ("rec", wr)):
            if len(df):
                picks.append((kind, df.iloc[0]))
        seen = set()
        for kind, r in picks:
            if r["player_id"] in seen:
                continue
            seen.add(r["player_id"])
            parts = []
            if r["attempts"] > 0:
                parts.append(f"{int(r['completions'])}/{int(r['attempts'])} C/A, {int(r['passing_yards'])} Pass Yds, {int(r['passing_tds'])} TD")
            if r["carries"] >= 3 or kind == "rush":
                parts.append(f"{int(r['carries'])} Car, {int(r['rushing_yards'])} Rush Yds" + (f", {int(r['rushing_tds'])} TD" if r["rushing_tds"] else ""))
            if r["targets"] > 0 and (kind == "rec" or r["receptions"] >= 3):
                parts.append(f"{int(r['receptions'])} Rec, {int(r['receiving_yards'])} Rec Yds" + (f", {int(r['receiving_tds'])} TD" if r["receiving_tds"] else ""))
            from .season import nkey
            out.append({"name": r["player_display_name"], "nkey": nkey(r["player_display_name"]), "team": team(tm),
                        "summary": " • ".join(parts), "impact": round(float(r.get("fantasy_points_ppr") or 0), 2)})
    return sorted(out, key=lambda x: -x["impact"])


def _model(away, home, ratings, ml_away, ml_home, spread_line, total_line):
    """Win probability, fair line and projected score from SRS ratings (+1.5 pts home field)."""
    ta, th = ratings.get(away, {}), ratings.get(home, {})
    margin = float(th.get("srs") or 0) - float(ta.get("srs") or 0) + 1.5
    p_home = 1 / (1 + np.exp(-margin / 6.8))
    lg = 22.0
    hp = (float(th.get("pf_pg") or lg) + float(ta.get("pa_pg") or lg)) / 2 + 0.75
    ap = (float(ta.get("pf_pg") or lg) + float(th.get("pa_pg") or lg)) / 2 - 0.75
    fair_spread = -round(margin * 2) / 2
    fav, dog = (home, away) if margin >= 0 else (away, home)
    m = {"pre_away_prob": round(1 - p_home, 4), "pre_home_prob": round(p_home, 4),
         "model_away": round(1 - p_home, 4), "model_home": round(p_home, 4),
         "fair_away_american": _american(1 - p_home), "fair_home_american": _american(p_home),
         "fair_spread_home": fair_spread, "fair_spread_label": f"{fav} -{abs(fair_spread):g}" if fair_spread else "PK",
         "fair_total": round((hp + ap) * 2) / 2, "proj_score": f"{away} {round(ap)} - {home} {round(hp)}",
         "away_proj_pts": round(ap, 1), "home_proj_pts": round(hp, 1)}
    pa, ph = _ml_prob(ml_away), _ml_prob(ml_home)
    cons = None
    if pa and ph:
        s = pa + ph
        cons = {"away": round(pa / s, 4), "home": round(ph / s, 4)}
        e_away, e_home = m["model_away"] - cons["away"], m["model_home"] - cons["home"]
        pick, edge, mp, mk = (away, e_away, m["model_away"], cons["away"]) if e_away > e_home else (home, e_home, m["model_home"], cons["home"])
        dec = 1 / mk if mk else 2
        kelly = max(0.0, (mp * dec - 1) / (dec - 1)) if dec > 1 else 0
        m.update({"pick_team": pick, "pick_model_prob": round(mp, 4), "pick_mkt_prob": round(mk, 4), "pick_venue": "Sportsbooks",
                  "pick_edge": round(edge, 4), "pick_ev_roi": round(100 * (mp * dec - 1), 1), "kelly_pct": round(100 * kelly / 4, 2),
                  "arb_gap": 0, "upset_alert": bool(edge > 0.05 and mk < 0.5),
                  "bet_grade": "A+ STRONG +EV" if edge >= 0.08 else "A +EV" if edge >= 0.05 else "B Lean" if edge >= 0.02 else "C Pass"})
    return m, cons


def build(games, weekly, season, standings_rows, ratings):
    """Return (live_scoreboard dict, markets.games list)."""
    g = games[(games["season"] == season) & (games["game_type"] == "REG")].copy()
    if g.empty:
        return None, None
    g["away"], g["home"] = g["away_team"].map(team), g["home_team"].map(team)
    g = g.sort_values(["gameday", "gametime", "game_id"])
    done = g.dropna(subset=["home_score", "away_score"])
    left = g[g["home_score"].isna()]
    completed_week = int(done["week"].max()) if len(done) else 0
    upcoming_week = int(left["week"].min()) if len(left) else completed_week
    names = {r["abbr"]: r["name"] for r in standings_rows}

    # records after each completed game
    rec, after = {}, {}
    for _, r in done.iterrows():
        for side, opp in (("home", "away"), ("away", "home")):
            t = r[side]
            w, l, ti = rec.get(t, (0, 0, 0))
            d = r[f"{side}_score"] - r[f"{opp}_score"]
            rec[t] = (w + (d > 0), l + (d < 0), ti + (d == 0))
            after[(r["game_id"], t)] = _rec(*rec[t])
    cur = {t: _rec(*v) for t, v in rec.items()}

    def gid(r):
        e = r.get("espn")
        return str(int(float(e))) if pd.notna(e) and str(e) not in ("", "nan") else r["game_id"]

    finals, sched, mk = [], [], []
    for _, r in done[done["week"] == completed_week].iterrows():
        utc, _lbl = _kick(r)
        ot = " (OT)" if r.get("overtime") == 1 else ""
        a, h = int(r["away_score"]), int(r["home_score"])
        finals.append({"id": gid(r), "week": int(r["week"]), "date": utc, "away": r["away"], "home": r["home"],
                       "away_score": a, "home_score": h, "away_record": after.get((r["game_id"], r["away"]), ""),
                       "home_record": after.get((r["game_id"], r["home"]), ""), "state": "post",
                       "status_detail": "Final" + ot, "short_name": f"{r['away']} @ {r['home']}",
                       "leaders": _leaders(weekly, r["game_id"]) if weekly is not None else []})
        m, cons = _model(r["away"], r["home"], ratings, r.get("away_moneyline"), r.get("home_moneyline"), r.get("spread_line"), r.get("total_line"))
        mk.append({"away": r["away"], "home": r["home"], "kickoff": utc, "week": int(r["week"]),
                   "status": {"live": False, "ended": True, "score": f"{r['away']} {a} - {r['home']} {h}", "period": "FT", "elapsed": None},
                   "pm": None, "ks": None, "cons": cons, "away_name": names.get(r["away"], r["away"]), "home_name": names.get(r["home"], r["home"]),
                   "espn_state": "post", "espn_detail": "Final" + ot, "away_record": cur.get(r["away"], ""), "home_record": cur.get(r["home"], ""),
                   "away_score": a, "home_score": h, "leaders": finals[-1]["leaders"], "ai_model": m, "id": gid(r)})
    for _, r in left[left["week"] == upcoming_week].iterrows():
        utc, lbl = _kick(r)
        sl = r.get("spread_line")
        line = ""
        if pd.notna(sl):
            sl = float(sl)  # nflverse: positive = home team favored by that many
            line = "PK" if sl == 0 else (f"{r['home']} -{abs(sl):g}" if sl > 0 else f"{r['away']} -{abs(sl):g}")
        tot = float(r["total_line"]) if pd.notna(r.get("total_line")) else None
        sched.append({"id": gid(r), "week": int(r["week"]), "date": utc, "away": r["away"], "home": r["home"],
                      "away_score": 0, "home_score": 0, "away_record": cur.get(r["away"], "0-0"), "home_record": cur.get(r["home"], "0-0"),
                      "state": "pre", "status_detail": lbl, "short_name": f"{r['away']} @ {r['home']}", "period": "NS",
                      "away_name": names.get(r["away"], r["away"]), "home_name": names.get(r["home"], r["home"]),
                      "line": line, "total": tot})
        m, cons = _model(r["away"], r["home"], ratings, r.get("away_moneyline"), r.get("home_moneyline"), sl, tot)
        mk.append({"away": r["away"], "home": r["home"], "kickoff": utc, "week": int(r["week"]),
                   "status": {"live": False, "ended": False, "score": None, "period": "NS", "elapsed": None},
                   "pm": None, "ks": None, "cons": cons, "away_name": names.get(r["away"], r["away"]),
                   "home_name": names.get(r["home"], r["home"]), "espn_state": "pre", "espn_detail": lbl,
                   "away_record": cur.get(r["away"], "0-0"), "home_record": cur.get(r["home"], "0-0"),
                   "line": line, "total": tot, "ai_model": m, "id": gid(r)})
    # markets.games is the open slate (finals live in week_finals), matching the original data's layout
    mk = [x for x in mk if not x["status"]["ended"]]
    sb = {"completed_week": completed_week, "upcoming_week": upcoming_week, "mnf_folded_teams": [],
          "week_finals": finals, "next_week_schedule": sched}
    return sb, mk
