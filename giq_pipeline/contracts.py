"""Player contracts from OverTheCap (via nflverse `historical_contracts`), mapped onto the
dashboard's `spotrac` block: current deal, 2026 cap breakdown, dead money and cut/trade
scenarios, career earnings, contract history and draft pedigree.
"""
import numpy as np
import pandas as pd

from .season import nkey

CAP_YEAR = "2026"


def _m(x):
    """OTC figures are in millions."""
    try:
        x = float(x)
        return 0 if np.isnan(x) else int(round(x * 1e6))
    except Exception:
        return 0


def _years(hist):
    out = {}
    for y in (hist if hist is not None else []):
        try:
            out[int(y.get("year"))] = y
        except Exception:
            pass
    return out


def pedigree(r, college=""):
    col = college or (r.get("college") if r is not None else "") or ""
    ok = lambda k: r is not None and pd.notna(r.get(k)) and r.get(k)
    if ok("draft_round") and ok("draft_year"):
        pick = f" (#{int(r['draft_overall'])})" if ok("draft_overall") else ""
        return f"{int(r['draft_year'])} Rd {int(r['draft_round'])}{pick} • {col}".strip(" •")
    return f"Undrafted • {col}".strip(" •")


def spotrac_block(r, league_cap):
    """Build the dashboard's contract fields from one active OTC contract row."""
    yrs = _years(r.get("season_history"))
    cur = int(CAP_YEAR)
    y = yrs.get(cur, {})
    prorate = lambda yy: _m(yy.get("prorated_bonus"))
    gtd = lambda yy: _m(yy.get("guaranteed_salary"))
    future = [k for k in yrs if k > cur]
    pro_now, pro_future = prorate(y), sum(prorate(yrs[k]) for k in future)
    gtd_now, gtd_future = gtd(y), sum(gtd(yrs[k]) for k in future)
    cap = _m(y.get("cap_number"))
    estimated = False
    if not y and _m(r.get("apy")):
        # deal signed after OTC's year-by-year table was cut (2026 rookies, new signings): APY-based estimate
        estimated = True
        n_ = int(r["years"]) if pd.notna(r.get("years")) else 1
        apy_, gtd_all = _m(r.get("apy")), _m(r.get("guaranteed"))
        bonus_pro = max(gtd_all - apy_, 0) // max(min(n_, 5), 1)  # rough per-year bonus proration
        cap = apy_
        pro_now, pro_future = bonus_pro, bonus_pro * max(min(n_, 5) - 1, 0)
        gtd_now = min(max(gtd_all - pro_now - pro_future, 0), max(cap - pro_now, 0))
        gtd_future = max(gtd_all - pro_now - pro_future - gtd_now, 0)
    dead_pre_release = pro_now + pro_future + gtd_now + gtd_future
    scen = [
        {"timing": "RELEASE Pre-June 1st", "dead_2026": dead_pre_release, "dead_2027": 0, "savings_2026": cap - dead_pre_release},
        {"timing": "TRADE Pre-June 1st", "dead_2026": pro_now + pro_future, "dead_2027": 0, "savings_2026": cap - pro_now - pro_future},
        {"timing": "RELEASE Post-June 1st", "dead_2026": pro_now + gtd_now, "dead_2027": pro_future + gtd_future, "savings_2026": cap - pro_now - gtd_now},
        {"timing": "TRADE Post-June 1st", "dead_2026": pro_now, "dead_2027": pro_future, "savings_2026": cap - pro_now},
    ]
    start = int(r["year_signed"]) if pd.notna(r.get("year_signed")) else cur
    n = int(r["years"]) if pd.notna(r.get("years")) else 1
    first = yrs.get(start, {})
    hist = []
    for h in (r.get("contract_history") if r.get("contract_history") is not None else []):
        ys, yy = h.get("year_signed"), h.get("yrs")
        if ys is None:
            continue
        ys, yy = int(ys), int(yy or 1)
        hist.append({"years": f"{ys}–{ys + yy - 1}", "type": h.get("contract_type") or "", "team": h.get("team") or "",
                     "value": _m(h.get("total")), "apy": _m(h.get("apy")), "guar": _m(h.get("guarantees")),
                     "earned": f"${_m(h.get('amount_earned')):,}"})
    return {
        "otc_url": r.get("player_page") or "", "source": "OverTheCap via nflverse",
        "years": n, "total_value": _m(r.get("value")), "apy": _m(r.get("apy")), "total_guaranteed": _m(r.get("guaranteed")),
        "signing_bonus": prorate(first) * min(n, 5) if first else 0,
        "free_agent_year": f"{start + n} UFA", "contract_signed": start,
        "cap_hit_2026": cap, "cap_estimated": estimated, "cap_pct_2026": round(100 * cap / league_cap, 2) if league_cap else round(100 * float(y.get("cap_percent") or 0), 2),
        "cash_2026": _m(y.get("cash_paid")), "dead_cap_2026": dead_pre_release,
        "base_salary_2026": _m(y.get("base_salary")), "signing_proration_2026": pro_now,
        "roster_bonus_2026": _m(y.get("roster_bonus")) + _m(y.get("per_game_roster_bonus")),
        "workout_bonus_2026": _m(y.get("workout_bonus")),
        "career_earnings_total": sum(_m(v.get("cash_paid")) for k, v in yrs.items() if k <= cur),
        "draft_pedigree": pedigree(r), "scenarios": scen, "contract_history": hist[::-1],
    }


def apply(D, contracts, id_of, log=print):
    """Overwrite each player's `spotrac` block with OverTheCap data and rebuild the cap summaries.
    id_of: {profile index -> gsis_id} for players matched to nflverse this run."""
    league_cap = (D.get("salary_cap") or {}).get("league_cap_2026") or 301_200_000
    # the active deal; failing that, the newest deal that still covers this season (mid-season signings, trades)
    c = contracts.copy()
    c["covers"] = (c["year_signed"].fillna(0) + c["years"].fillna(0)) > int(CAP_YEAR)
    act = c[(c["is_active"] == True) | c["covers"]].copy()  # noqa: E712
    act["_rank"] = act["is_active"].astype(int) * 10000 + act["year_signed"].fillna(0)
    act = act.sort_values("_rank").groupby(["otc_id"]).tail(1)
    nick = {r["name"].split()[-1]: r["abbr"] for r in D.get("nfl_standings", [])}
    act["abbr"] = act["team"].map(lambda t: nick.get(str(t).split()[-1]) if isinstance(t, str) else None)
    act["k"] = act["player"].map(nkey)
    by_gsis = {g: r for g, r in zip(act["gsis_id"], act.to_dict("records")) if isinstance(g, str) and g}
    by_k = {}
    for r in act.to_dict("records"):
        by_k.setdefault(r["k"], []).append(r)
    # draft info also exists for players whose deal isn't "active" (e.g. on rookie deals not flagged)
    drafts = contracts.dropna(subset=["gsis_id"]).sort_values("year_signed").groupby("gsis_id").tail(1).set_index("gsis_id")

    n_upd = n_ped = 0
    for i, p in enumerate(D["nfl_players"]):
        g = id_of.get(i)
        r = by_gsis.get(g) if g else None
        if r is None:
            cands = by_k.get(nkey(p["name"]), [])
            same = [c for c in cands if c["abbr"] == p.get("team")]
            r = same[0] if same else (cands[0] if len(cands) == 1 else None)
        if r is not None:
            old = p.get("spotrac") or {}
            blk = spotrac_block(r, league_cap)
            p["spotrac"] = {**{k: v for k, v in old.items() if k not in blk}, **blk}
            n_upd += 1
        elif g and g in drafts.index and p.get("spotrac"):
            p["spotrac"]["draft_pedigree"] = pedigree(drafts.loc[g], p.get("college"))
            n_ped += 1

    # cap page summaries
    sc = D.setdefault("salary_cap", {})
    profs = [p for p in D["nfl_players"] if (p.get("spotrac") or {}).get("source") == "OverTheCap via nflverse"]
    sc["otc_matched_players"] = len(profs)
    tot = sum(p["spotrac"]["cap_hit_2026"] for p in profs) or 1
    grp = {}
    for p in profs:
        grp[p["pos_group"]] = grp.get(p["pos_group"], 0) + p["spotrac"]["cap_hit_2026"]
    sc["pos_cap_pct"] = {k: round(100 * v / tot, 1) for k, v in sorted(grp.items(), key=lambda kv: -kv[1])}
    top, seen = [], set()
    for p in sorted(profs, key=lambda p: -p["spotrac"]["cap_hit_2026"]):
        if p["name"] in seen:
            continue
        seen.add(p["name"])
        s = p["spotrac"]
        sc_ = {x["timing"]: x for x in s["scenarios"]}
        top.append({"uid": p["id"], "name": p["name"], "team": p.get("team"), "pos": p.get("pos"), "age": p.get("age"),
                    "cap_hit_2026": s["cap_hit_2026"], "apy": s["apy"], "total_value": s["total_value"],
                    "guaranteed": s["total_guaranteed"], "career_earnings": s["career_earnings_total"],
                    "trade_pre_save": sc_["TRADE Pre-June 1st"]["savings_2026"],
                    "cut_pre_save": sc_["RELEASE Pre-June 1st"]["savings_2026"], "dead_cap_2026": s["dead_cap_2026"]})
        if len(top) >= 50:
            break
    sc["top_contracts"] = top
    log(f"  contracts: {n_upd:,} players from OverTheCap · {n_ped} draft-pedigree fixes")
    return n_upd
