"""Orchestrates a full refresh: nflverse -> season tables -> grades -> data.json (+ embedded dashboard)."""
import copy
import gzip
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import contracts, grading, scoreboard, sources, standings
from .config import DEF_GROUPS, ROSTER_STATUS, SEASON, layout, team
from .season import derive, nkey, player_season

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = os.path.join(ROOT, "seed", "data_seed.json.gz")
TEMPLATE = os.path.join(ROOT, "template", "dashboard_template.html.gz")
PLACEHOLDER = "/*__GIQ_DATA__*/null"


def load_json(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf8") as f:
        return json.load(f)


def ingest(season=SEASON, local_dir=None, log=print):
    t = time.time()
    kw = {"local_dir": local_dir}
    weekly = sources.load("weekly", season, **kw)
    roster = sources.load("roster", season, **kw)
    players = sources.load("players", None, max_age=86400, **kw)
    games = sources.load("games", None, **kw)
    try:
        snaps = sources.load("snaps", season, **kw)
    except Exception as e:
        log(f"  ! snaps unavailable: {e}")
        snaps = None
    try:
        pbp = sources.load("pbp", season, columns=["season_type", "week", "rush_attempt", "pass_attempt", "rusher_player_id",
                                                   "receiver_player_id", "success"], **kw)
    except Exception as e:
        log(f"  ! play-by-play unavailable: {e}")
        pbp = None
    try:
        con = sources.load("contracts", None, max_age=86400, **kw)
    except Exception as e:
        log(f"  ! contracts unavailable: {e}")
        con = None
    log(f"  ingest {time.time() - t:.1f}s · weekly rows {len(weekly):,} · through week {int(weekly['week'].max())}")
    return dict(weekly=weekly, roster=roster, players=players, games=games, snaps=snaps, pbp=pbp, contracts=con)


# ---------------------------------------------------------------------------- matching
def match_players(base_players, season_df):
    """Map season row index -> base profile index."""
    by_kt, by_kg, by_k = {}, {}, {}
    for i, p in enumerate(base_players):
        k = nkey(p.get("name"))
        by_kt.setdefault((k, p.get("team")), []).append(i)
        by_kg.setdefault((k, p.get("pos_group")), []).append(i)
        by_k.setdefault(k, []).append(i)
    out, used = {}, set()
    for ri, r in season_df.iterrows():
        k = r["nkey"]
        cand = by_kt.get((k, r["team"])) or by_kg.get((k, r["pos_group"])) or (by_k.get(k) if len(by_k.get(k, [])) == 1 else None)
        if cand:
            # prefer a regular (non practice-squad) profile
            cand = sorted(cand, key=lambda i: base_players[i].get("roster_status") == "Practice Squad")
            i = cand[0]
            if i not in used:
                out[ri] = i
                used.add(i)
    return out


# ---------------------------------------------------------------------------- sheets
def _r1(x):
    return round(float(x), 1)


def build_sheets(season_df, name_of, base, log=print):
    S = season_df
    keep = {k: {(r["player"], r["team"]): r for r in base.get(k, [])} for k in
            ("nfl_receiving", "nfl_rushing", "nfl_scrimmage", "nfl_passing", "nfl_defense", "nfl_scoring")}

    def row(sheet, r, **fields):
        nm = name_of.get(r.name, r["name"])
        old = keep[sheet].get((nm, r["team"])) or {}
        gs = r.get("gs")
        out = {"rk": 0, "player": nm, "age": int(r["age"]) if pd.notna(r.get("age")) else old.get("age"),
               "team": r["team"], "pos": r["pos"], "g": int(r["g"]),
               "gs": int(gs) if pd.notna(gs) else old.get("gs", 0)}
        out.update(fields)
        merged = dict(old)
        merged.update(out)
        return merged

    rec, rush, scr, pas, dfn, sco = [], [], [], [], [], []
    for _, r in S.iterrows():
        d = derive(r)
        g = max(int(r["g"]), 1)
        tgt, rc, cyd = r["targets"], r["receptions"], r["receiving_yards"]
        car, ryd = r["carries"], r["rushing_yards"]
        if tgt > 0:
            rec.append(row("nfl_receiving", r, tgt=int(tgt), rec=int(rc), yds=int(cyd), ypr=_r1(d["ypr"]), td=int(r["receiving_tds"])))
        if car > 0:
            rush.append(row("nfl_rushing", r, att=int(car), yds=int(ryd), td=int(r["rushing_tds"]), fd=int(r["rushing_first_downs"]),
                            succ_pct=_r1(r["rush_succ"]) if pd.notna(r.get("rush_succ")) else 0, ypa=_r1(d["ypc"]),
                            ypg=_r1(ryd / g), apg=_r1(car / g), fmb=int(r["rushing_fumbles"] + r["receiving_fumbles"])))
        if tgt > 0 or car > 0:
            scr.append(row("nfl_scrimmage", r, tgt=int(tgt), rec=int(rc), rec_yds=int(cyd), ypr=_r1(d["ypr"]),
                           rec_td=int(r["receiving_tds"]), rec_1d=int(r["receiving_first_downs"]),
                           rec_succ=_r1(r["rec_succ"]) if pd.notna(r.get("rec_succ")) else 0, rpg=_r1(rc / g),
                           rec_ypg=_r1(cyd / g), catch_pct=_r1(d["catch_pct"]), ypt=_r1(d["ypt"]), att=int(car),
                           rush_yds=int(ryd), rush_td=int(r["rushing_tds"]), rush_1d=int(r["rushing_first_downs"]),
                           rush_succ=_r1(r["rush_succ"]) if pd.notna(r.get("rush_succ")) else 0, ypa=_r1(d["ypc"]),
                           rush_ypg=_r1(ryd / g), apg=_r1(car / g), touch=int(d["touch"]),
                           yptch=_r1(d["scrim"] / d["touch"]) if d["touch"] else 0, yscm=int(d["scrim"]),
                           rrtd=int(d["rrtd"]), fmb=int(r["rushing_fumbles"] + r["receiving_fumbles"])))
        if r["attempts"] >= 10:
            att = r["attempts"]
            yac = r["passing_yards_after_catch"]
            pas.append(row("nfl_passing", r, cmp=int(r["completions"]), att=int(att), cmp_pct=_r1(d["cmp_pct"]),
                           pass_yds=int(r["passing_yards"]), ypa=round(d["ypa_pass"], 2), ypg=_r1(r["passing_yards"] / g),
                           iay=int(r["passing_air_yards"]), iay_pa=_r1(d["iay_pa"]),
                           cay=int(r["passing_yards"] - yac), cay_cmp=_r1((r["passing_yards"] - yac) / max(r["completions"], 1)),
                           cay_pa=_r1((r["passing_yards"] - yac) / att), yac=int(yac), yac_cmp=_r1(yac / max(r["completions"], 1)),
                           pass_td=int(r["passing_tds"]), pass_int=int(r["passing_interceptions"]),
                           epa_db=round(d["epa_db"], 3), cpoe=_r1(r["cpoe"]) if pd.notna(r.get("cpoe")) else 0))
        def_any = d["tackles"] + r["def_sacks"] + r["def_pass_defended"] + r["def_interceptions"] + r["def_fumbles_forced"]
        if def_any > 0:
            dfn.append(row("nfl_defense", r, ints=int(r["def_interceptions"]), int_yds=int(r["def_interception_yards"]),
                           int_td=int(r["def_tds"]) if r["def_interceptions"] else 0, pd=int(r["def_pass_defended"]),
                           ff=int(r["def_fumbles_forced"]), fr=int(r["fumble_recovery_opp"]),
                           fr_yds=int(r["fumble_recovery_yards_opp"]), fr_td=int(r["fumble_recovery_tds"]),
                           sk=float(r["def_sacks"]), comb=int(d["tackles"]), solo=int(d["solo"]), ast=int(d["ast"]),
                           tfl=float(r["def_tackles_for_loss"]), qbhits=int(r["def_qb_hits"]), sfty=int(r["def_safeties"])))
        if d["pts"] > 0:
            sco.append(row("nfl_scoring", r, rsh_td=int(r["rushing_tds"]), rec_td=int(r["receiving_tds"]),
                           all_td=int(d["all_td"]), x2pm=int(d["two"]), xpm=int(r["pat_made"]), xpa=int(r["pat_att"]),
                           fgm=int(r["fg_made"]), fga=int(r["fg_att"]), pts=int(d["pts"]), pts_g=_r1(d["pts"] / g)))

    def rank(rows, key):
        rows.sort(key=key, reverse=True)
        for i, x in enumerate(rows):
            x["rk"] = i + 1
        return rows

    out = {
        "nfl_receiving": rank(rec, lambda x: (x["yds"], x["rec"])),
        "nfl_rushing": rank(rush, lambda x: (x["yds"], x["att"])),
        "nfl_scrimmage": rank(scr, lambda x: (x["yscm"], x["touch"])),
        "nfl_passing": rank(pas, lambda x: (x["pass_yds"], x["att"])),
        "nfl_defense": rank(dfn, lambda x: (x["sk"], x["comb"])),
        "nfl_scoring": rank(sco, lambda x: (x["pts"], x["fgm"])),
    }
    log("  sheets " + " · ".join(f"{k.split('_')[1]} {len(v)}" for k, v in out.items()))
    return out


# ---------------------------------------------------------------------------- players
def _sheets_for(r):
    s = []
    if r["attempts"] >= 10:
        s.append("Passing")
    if r["targets"] > 0 or r["carries"] > 0:
        s += ["Scrimmage"]
    if r["targets"] > 0:
        s.append("Receiving")
    if r["carries"] > 0:
        s.append("Rushing")
    s.append("Defense")
    s.append("Scoring")
    return s


def new_profile(r, idx):
    grp = r["pos_group"]
    return {
        "id": f"NFL-P{idx}", "name": r["name"], "age": int(r["age"]) if pd.notna(r.get("age")) else None,
        "team": r["team"], "pos": r["pos"], "pos_group": grp, "g": int(r["g"]), "gs": int(r["gs"]) if pd.notna(r.get("gs")) else 0,
        "awards": "", "sheets": _sheets_for(r), "nkey": r["nkey"],
        "roster_status": ROSTER_STATUS.get(r.get("roster_status"), "Active"),
        "jersey": str(int(r["jersey"])) if pd.notna(r.get("jersey")) else "", "college": r.get("college") or "",
        "ht": r.get("ht") or "", "wt": str(int(r["wt"])) if pd.notna(r.get("wt")) else "",
        "exp": (f"{int(r['exp'])} yrs" if pd.notna(r.get("exp")) and int(r["exp"]) > 0 else "R"),
        "headshot": r.get("headshot") or "", "legacy_seasons": [], "career_totals": {}, "added_by_pipeline": True,
    }


def update_players(base_players, S, match, scales, model_by_id=None, log=print):
    players = base_players
    by_profile = {pi: ri for ri, pi in match.items()}
    added = 0
    # new players: regular-season production, not in the dataset yet
    for ri, r in S.iterrows():
        if ri in match or r["pos_group"] not in grading.FEATURES or r["g"] < 1:
            continue
        v = grading.stat_view(r)
        if grading.value_score(v, r["pos_group"]) <= 0:
            continue
        players.append(new_profile(r, len(players) + 1))
        match[ri] = len(players) - 1
        by_profile[len(players) - 1] = ri
        added += 1

    views = {}
    for pi, ri in by_profile.items():
        p, r = players[pi], S.loc[ri]
        if p.get("roster_status") == "Practice Squad" and not isinstance(p.get("headline"), list) and not p.get("added_by_pipeline"):
            # scouting-style practice squad profile: keep it, but move team / status with the roster
            if r.get("roster_status") in ROSTER_STATUS:
                p["team"] = r["team"]
            continue
        views[pi] = grading.stat_view(r)

    # grades per group
    groups = {}
    for pi, v in views.items():
        groups.setdefault(players[pi]["pos_group"], []).append((pi, v))
    mp = {}
    if model_by_id:
        for pi, ri in by_profile.items():
            m = model_by_id.get(S.loc[ri, "player_id"])
            if m:
                mp[pi] = m["ros_pg_pred"]
    graded = {}
    for grp, rows in groups.items():
        graded.update(grading.grade_group(rows, grp, scales.get(grp, []), model_pred=mp))

    # card fields
    for pi, v in views.items():
        p, r = players[pi], S.loc[by_profile[pi]]
        grp = p["pos_group"]
        if grp == "OL":
            p["g"], p["gs"] = int(r["g"]), int(r["gs"]) if pd.notna(r.get("gs")) else p.get("gs", 0)
            p["team"] = r["team"]
            continue
        adj = (model_by_id or {}).get(r["player_id"], {}).get("pace_adj", 1.0)
        labels, raw, head, proj, pm = grading.card_fields(v, grp, pace_adj=adj)
        if p.get("roster_status") == "Practice Squad" and r.get("roster_status") == "ACT":
            p["roster_status"] = "Active"
        p.update({"g": int(r["g"]), "team": r["team"], "radar_labels": labels, "radar_raw": raw, "headline": head,
                  "proj_17g": proj, "primary_metric": pm})
        if pd.notna(r.get("gs")):
            p["gs"] = int(r["gs"])
        if pd.notna(r.get("age")):
            p["age"] = int(r["age"])
        if pi in graded:
            p["ai_grade"] = graded[pi][0]
            p["tier"] = grading.tier(p["ai_grade"])
        p["live_2026"] = {
            "g": int(r["g"]), "pass_yds": int(v["pass_yds"]), "pass_td": int(v["pass_td"]), "pass_int": int(v["int"]),
            "pass_epa": round(v["pass_epa"], 1), "cpoe": round(v["cpoe"], 1), "rush_yds": int(v["rush_yds"]),
            "rush_td": int(v["rush_td"]), "rush_epa": round(v["rush_epa"], 1), "rec": int(v["rec"]), "tgt": int(v["tgt"]),
            "rec_yds": int(v["rec_yds"]), "rec_td": int(v["rec_td"]), "rec_epa": round(v["rec_epa"], 1),
            "wopr": round(v["wopr"], 2), "target_share": round(100 * v["tshare"], 1),
            "air_yards_share": round(100 * float(r.get("air_yards_share") or 0), 1),
            "fantasy_ppr": round(float(r["fantasy_points_ppr"]), 1), "fantasy_std": round(float(r["fantasy_points"]), 1),
        }
        m = (model_by_id or {}).get(r["player_id"])
        if m:
            p["ai_projection"] = {"ros_per_game": round(m["ros_pg_pred"], 2), "to_date_per_game": round(m["val_pg"], 2),
                                  "trend": "up" if m["pace_adj"] > 1.05 else ("down" if m["pace_adj"] < 0.95 else "steady")}

    # radar percentiles + positional rank, per group
    for grp, rows in groups.items():
        idx = [pi for pi, _ in rows if players[pi].get("radar_raw") and players[pi]["g"] >= 1]
        if not idx:
            continue
        lab = layout(grp)
        M = pd.DataFrame([players[pi]["radar_raw"] for pi in idx], index=idx)
        qual = pd.Series([players[pi]["g"] >= 3 for pi in idx], index=idx)
        ref = M[qual] if qual.sum() >= 10 else M
        for c in M.columns:
            col = ref[c].sort_values().to_numpy()
            pct = np.searchsorted(col, M[c].to_numpy(), side="right") / max(len(col), 1) * 100
            for pi, x in zip(idx, pct):
                players[pi].setdefault("radar_pct", [0] * len(M.columns))
                rp = players[pi]["radar_pct"]
                if len(rp) != len(M.columns):
                    rp = players[pi]["radar_pct"] = [0] * len(M.columns)
                rp[c] = int(np.clip(round(x), 1, 99))
        _ = lab
    for p in players:
        if p.get("ai_grade") is None:
            p["ai_grade"] = 60
            p["tier"] = grading.tier(60)
    for grp in {p["pos_group"] for p in players}:
        grp_rows = [p for p in players if p["pos_group"] == grp and p.get("roster_status") != "Practice Squad"]
        for i, p in enumerate(sorted(grp_rows, key=lambda p: -(p.get("ai_grade") or 0))):
            p["pos_rank"] = i + 1
    log(f"  players updated {len(views):,} · new {added} · graded {len(graded):,}")
    return players, len(views), added


def last_games(weekly):
    """Most recent game per player as a short box-score line (replaces the snapshot's old 'last game' note)."""
    w = weekly[weekly["season_type"] == "REG"].sort_values("week").groupby("player_id").tail(1)
    out = {}
    for _, r in w.iterrows():
        f = lambda c: float(r.get(c) or 0)
        parts = []
        if f("attempts") >= 5:
            parts.append(f"{int(f('completions'))}/{int(f('attempts'))} C/A, {int(f('passing_yards'))} Pass Yds, {int(f('passing_tds'))} TD")
        if f("carries") >= 3:
            parts.append(f"{int(f('carries'))} Car, {int(f('rushing_yards'))} Rush Yds" + (f", {int(f('rushing_tds'))} TD" if f("rushing_tds") else ""))
        if f("targets") >= 1 and f("attempts") < 5:
            parts.append(f"{int(f('receptions'))} Rec, {int(f('receiving_yards'))} Rec Yds" + (f", {int(f('receiving_tds'))} TD" if f("receiving_tds") else ""))
        tk = f("def_tackles_solo") + f("def_tackle_assists") + f("def_tackles_with_assist")
        if tk or f("def_sacks") or f("def_interceptions"):
            d = [f"{int(tk)} Tkl"] + ([f"{f('def_sacks'):g} Sk"] if f("def_sacks") else []) + ([f"{int(f('def_interceptions'))} INT"] if f("def_interceptions") else [])
            parts.append(", ".join(d))
        if f("fg_att") or f("pat_att"):
            parts.append(f"{int(f('fg_made'))}/{int(f('fg_att'))} FG, {int(f('pat_made'))}/{int(f('pat_att'))} XP")
        if not parts:
            continue
        opp = team(r.get("opponent_team"))
        out[r["player_id"]] = {"game": f"{team(r['team'])} vs {opp}", "week": int(r["week"]), "state": "post", "status": "Final",
                               "summary": " • ".join(parts), "pass_yds": int(f("passing_yards")), "pass_td": int(f("passing_tds")),
                               "rush_yds": int(f("rushing_yards")), "rush_td": int(f("rushing_tds")), "rec": int(f("receptions")),
                               "rec_yds": int(f("receiving_yards")), "rec_td": int(f("receiving_tds")), "tackles": int(tk),
                               "sacks": f("def_sacks"), "ints": int(f("def_interceptions"))}
    return out


# ---------------------------------------------------------------------------- main
def run(base_path=None, out_dir=None, season=SEASON, model_outputs=None, train_model=False, local_dir=None,
        embed=True, log=print):
    t0 = time.time()
    out_dir = out_dir or os.path.join(ROOT, "dist")
    os.makedirs(out_dir, exist_ok=True)
    prev = os.path.join(out_dir, "data.json")
    base_path = base_path or (prev if os.path.exists(prev) else SEED)
    log(f"Gridiron IQ pipeline · season {season} · base {os.path.relpath(base_path, ROOT)}")
    seed = load_json(SEED)
    D = load_json(base_path)
    # grade scale per group comes from the original (hand-tuned) seed, so the scale never drifts
    scales = {}
    for p in seed["nfl_players"]:
        if p.get("roster_status") != "Practice Squad" and isinstance(p.get("headline"), list):
            scales.setdefault(p["pos_group"], []).append(p["ai_grade"])

    src = ingest(season, local_dir=local_dir, log=log)
    S = player_season(src["weekly"], src["roster"], src["players"], src["snaps"], src["pbp"])
    week = int(src["weekly"]["week"].max())

    model_by_id, model_meta = None, None
    if model_outputs and os.path.exists(model_outputs):
        mo = load_json(model_outputs)
        model_by_id = {r["player_id"]: r for r in mo["players"]}
        model_meta = mo.get("meta")
        log(f"  model outputs: {len(model_by_id):,} players ({model_meta.get('source', 'file')})")
    elif train_model:
        from . import model as ml
        from .config import HISTORY_SEASONS
        hist = sources.load_history(HISTORY_SEASONS, local_dir=local_dir)
        m, metrics, _ = ml.train(hist)
        pred = ml.predict_current(m, src["weekly"])
        model_by_id = {r["player_id"]: r for r in pred.to_dict("records")}
        model_meta = {"source": "local", **metrics}
        log(f"  model trained: MAE {metrics['mae_model']:.2f} vs baseline {metrics['mae_baseline_to_date']:.2f} "
            f"({metrics['rows_train']:,} training rows)")

    lg = last_games(src["weekly"])
    match = match_players(D["nfl_players"], S)
    log(f"  matched {len(match):,} of {len(S):,} season players to existing profiles")
    players, n_upd, n_new = update_players(D["nfl_players"], S, match, scales, model_by_id, log=log)
    # drop stale duplicates: an unmatched profile whose name/team/position matches an updated one
    matched_keys = {(nkey(players[pi]["name"]), players[pi]["team"], players[pi]["pos_group"]) for pi in match.values()}
    keep_idx = set(match.values())
    before = len(players)
    players = [p for i, p in enumerate(players)
               if i in keep_idx or (nkey(p["name"]), p.get("team"), p.get("pos_group")) not in matched_keys]
    if before != len(players):
        log(f"  removed {before - len(players)} duplicate profiles")
        remap = {id(p): i for i, p in enumerate(players)}
        old_players = D["nfl_players"]
        match = {ri: remap[id(old_players[pi])] for ri, pi in match.items() if id(old_players[pi]) in remap}
    for ri, pi in match.items():
        g_ = lg.get(S.loc[ri, "player_id"])
        if g_:
            players[pi]["live_game"] = g_
    D["nfl_players"] = players
    if src.get("contracts") is not None:
        contracts.apply(D, src["contracts"], {pi: S.loc[ri, "player_id"] for ri, pi in match.items()}, log=log)
    name_of = {ri: players[pi]["name"] for ri, pi in match.items()}
    D.update(build_sheets(S, name_of, D, log=log))

    rows, rec = standings.standings(src["games"], season, D["nfl_standings"])
    D["nfl_standings"] = rows
    if D.get("markets", {}).get("team_ratings"):
        standings.update_team_ratings(D["markets"]["team_ratings"], rec, src["games"], season)

    # scores, schedule, lines and game-level model picks
    sb, mkt_games = scoreboard.build(src["games"], src["weekly"], season, D["nfl_standings"],
                                     D.get("markets", {}).get("team_ratings", {}))
    if sb:
        D["live_scoreboard"] = sb
        mk = D.setdefault("markets", {})
        mk["games"] = mkt_games
        ups = [f"{g['away']} @ {g['home']}" for g in mkt_games if not g["status"]["ended"] and (g["ai_model"] or {}).get("upset_alert")]
        ms = mk.setdefault("model_summary", {})
        ms.update({"detected_upsets": len(ups), "upset_matchups": ups,
                   "positive_ev_count": sum(1 for g in mkt_games if (g["ai_model"] or {}).get("pick_edge", 0) > 0 and not g["status"]["ended"])})
        log(f"  scoreboard: week {sb['completed_week']} finals {len(sb['week_finals'])} · week {sb['upcoming_week']} games {len(sb['next_week_schedule'])}")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    g = src["games"]
    nxt = g[(g["season"] == season) & g["home_score"].isna() & (g["game_type"] == "REG")]["week"]
    sm = D.setdefault("sync_meta", {})
    sm.update({"generated_at": now, "last_synced": now, "week": week,
               "upcoming_week": int(nxt.min()) if len(nxt) else week,
               "nflverse_players_synced": int(len(S)), "pipeline": {
                   "source": "nflverse", "through_week": week, "players_updated": n_upd, "players_added": n_new,
                   "model": model_meta, "seconds": round(time.time() - t0, 1)}})
    if D.get("markets"):
        D["markets"]["generated_at"] = now

    D, nan_paths = _clean(D)
    if nan_paths:
        log(f"  note: {len(nan_paths)} missing values set to null (e.g. {', '.join(nan_paths[:3])})")
    out = os.path.join(out_dir, "data.json")
    with open(out + ".tmp", "w", encoding="utf8") as f:  # atomic: a failed run never leaves a broken file
        json.dump(D, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=_json_default)
    os.replace(out + ".tmp", out)
    log(f"  wrote {os.path.relpath(out, ROOT)} ({os.path.getsize(out) / 1e6:.1f} MB)")
    if embed and os.path.exists(TEMPLATE):
        with gzip.open(TEMPLATE, "rt", encoding="utf8") as f:
            tpl = f.read()
        data_url = os.environ.get("GIQ_DATA_URL", "")
        if data_url:  # the file will also pull future refreshes from here, even when opened locally
            tpl = tpl.replace('/*__GIQ_DATA_URL__*/""', json.dumps(data_url), 1)
        html = tpl.replace(PLACEHOLDER, json.dumps(D, separators=(",", ":"), ensure_ascii=False, default=_json_default).replace("</", "<\\/"), 1)
        hp = os.path.join(out_dir, "Gridiron_IQ_Dashboard.html")
        with open(hp + ".tmp", "w", encoding="utf8") as f:
            f.write(html)
        os.replace(hp + ".tmp", hp)
        log(f"  wrote {os.path.relpath(hp, ROOT)} ({os.path.getsize(hp) / 1e6:.1f} MB)")
    log(f"done in {time.time() - t0:.1f}s")
    return D


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return str(o)


def _clean(o, path="", found=None):
    """Replace NaN/inf with None so the JSON is valid; report where they came from."""
    found = [] if found is None else found
    if isinstance(o, dict):
        return {k: _clean(v, f"{path}.{k}", found)[0] for k, v in o.items()}, found
    if isinstance(o, list):
        return [_clean(v, f"{path}[]", found)[0] for v in o], found
    if isinstance(o, (float, np.floating)) and not np.isfinite(o):
        if path not in found:
            found.append(path)
        return None, found
    return o, found
