"""Discovery: try every combination of ideas, rank them the way a desk would, and freeze a short list.

The loop follows the systematic-desk process, and each step is recorded:
  1. Ideas        library blocks + ideas read from a paper (seeds); each family carries its economic mechanism.
  2. Space        every variant is listed BEFORE any run: block x parameter grid x regime filter x rebalance, plus
                  pairs of families. The space is hashed and timestamped (pre-registration); N = its size.
  3. In-sample    every variant is backtested on the period before `is_end` only, after costs.
  4. Search bias  N_eff from the variants' P&L correlation (effective_trials) -> expected best Sharpe of noise
                  (sr0) -> DSR per variant; PBO (CSCV) over the whole space; Hansen SPA p-value (best vs cash).
  5. Robustness   neighbours (one grid step, or the other rebalance), Sharpe at 2x costs, cost break-even,
                  share of profitable years.
  6. Short list   ranked by the robust Sharpe (below), diversified (correlation <= 0.7 to anything already
                  picked), frozen with a timestamp.
  7. Out-of-sample  only for the frozen short list, on request; every look is counted.

Robust Sharpe (criterion built here, not taken from one paper): RS = min(Sharpe at 2x costs, median Sharpe of
the variant and its neighbours). It combines two known failure modes - cost fragility (Harvey-Liu haircuts,
López de Prado's "costs x2") and isolated parameter spikes (plateau rule, Pardo) - into one number that only rewards
an edge that is both cheap enough and not a lone peak. test_discovery.py checks on simulated data that ranking by
RS picks a planted, smooth edge more often than ranking by raw Sharpe, and that on pure noise it does not invent one.
"""
import hashlib
import json
import math
import os
import time
from itertools import combinations
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app.core import workshop as ws
from backend.app.core.metrics import deflated_sharpe, effective_trials, pbo_cscv, spa_test

LEDGER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../data/discovery"))

GRIDS: Dict[str, List[Dict[str, float]]] = {
    "tsmom": [{"lookback": v} for v in (21, 63, 126, 252, 504)],
    "ma_cross": [{"fast": f, "slow": s} for f, s in ((10, 50), (20, 100), (50, 200), (100, 400))],
    "breakout": [{"n": v} for v in (20, 55, 100, 200)],
    "meanrev_z": [{"n": v, "z_full": 2.0} for v in (5, 10, 20, 60)],
    "vol_scaled_trend": [{"lookback": v, "t_full": 2.0} for v in (63, 126, 252, 504)],
    "bar_flow": [{"n": v} for v in (5, 20, 60, 120)],
    "ewmac": [{"fast": f, "slow": 4 * f} for f in (8, 16, 32, 64)],
    "high52": [{"n": v} for v in (63, 126, 252, 504)],
    "rsi_rev": [{"n": v, "band": 20.0} for v in (2, 5, 14, 30)],
    "vol_managed": [{"n": v} for v in (10, 20, 60, 120)],
    "clv_flow": [{"n": v} for v in (5, 20, 60, 120)],
}
BASE = {"tsmom": 3, "ma_cross": 2, "breakout": 1, "meanrev_z": 2, "vol_scaled_trend": 2, "bar_flow": 1,
        "ewmac": 1, "high52": 2, "rsi_rev": 2, "vol_managed": 1, "clv_flow": 1}
FAMILY = {"tsmom": "trend", "ma_cross": "trend", "breakout": "trend", "vol_scaled_trend": "trend",
          "meanrev_z": "reversal", "bar_flow": "flow", "ewmac": "trend", "high52": "trend", "rsi_rev": "reversal",
          "vol_managed": "volatility", "clv_flow": "flow"}
MECHANISM = {
    "trend": "Phản ứng chậm với thông tin + hedging/CTA flow kéo dài xu hướng (MOP 2012, Hurst-Ooi-Pedersen 2017)",
    "reversal": "Áp lực thanh khoản tạm thời bị đảo lại khi market maker hoàn vị thế (Nagel 2012)",
    "flow": "Dòng lệnh có thông tin đẩy giá theo hướng mất cân bằng (Kyle 1985, CKS 2014)",
    "volatility": "Lợi nhuận kỳ vọng không tăng theo vol ngắn hạn: giảm tiếp xúc khi vol cao (Moreira-Muir 2017)",
}
MAIN_PARAM = {"tsmom": "lookback", "ma_cross": "slow", "breakout": "n", "meanrev_z": "n",
              "vol_scaled_trend": "lookback", "bar_flow": "n", "ewmac": "fast", "high52": "n", "rsi_rev": "n",
              "vol_managed": "n", "clv_flow": "n"}


def _key(p: Dict[str, float]) -> str:
    return json.dumps(p, sort_keys=True)


def grids_with_seeds(seeds: Optional[List[Dict[str, Any]]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Library grids plus parameter values read from a paper, inserted in order of the main parameter."""
    g = {b: [dict(p) for p in v] for b, v in GRIDS.items()}
    seeded = {b: set() for b in g}
    for s in seeds or []:
        b = s.get("block")
        if b not in g:
            continue
        p = {**g[b][BASE[b]], **{k: v for k, v in (s.get("params") or {}).items() if k in g[b][0]}}
        try:
            ws.build_source([{"block": b, "params": p}])                  # outside the block's bounds: skipped
        except ValueError:
            continue
        if _key(p) not in {_key(x) for x in g[b]}:
            g[b].append(p)
        seeded[b].add(_key(p))
    for b in g:
        g[b].sort(key=lambda p: p[MAIN_PARAM[b]])
    return {b: [{**p, "_seed": _key(p) in seeded[b]} for p in v] for b, v in g.items()}


def space(seeds=None, filters=("none", "vol_low", "vol_high", "trend_align"), rebalances=("weekly", "monthly"),
          pairs=True) -> List[Dict[str, Any]]:
    g = grids_with_seeds(seeds)
    out = []
    for b, grid in g.items():
        for i, p in enumerate(grid):
            params = {k: v for k, v in p.items() if k != "_seed"}
            for f in filters:
                for rb in rebalances:
                    out.append({"kind": "single", "blocks": [b], "signals": [{"block": b, "params": params}],
                                "filter": f, "rebalance": rb, "pos": i, "seed": p["_seed"]})
    if pairs:
        for a, b in combinations(list(g), 2):
            if FAMILY[a] == FAMILY[b]:
                continue                                                   # two rules of one family = one idea twice
            sig = [{"block": x, "params": {k: v for k, v in g[x][min(BASE[x], len(g[x]) - 1)].items() if k != "_seed"}}
                   for x in (a, b)]
            for f in filters:
                for rb in rebalances:
                    out.append({"kind": "pair", "blocks": [a, b], "signals": sig, "filter": f, "rebalance": rb,
                                "pos": 0, "seed": False})
    for i, c in enumerate(out):
        c["id"] = i
        c["src"] = ws.build_source(c["signals"], "mean", c["filter"])
        c["label"] = label(c)
    return out


def label(c) -> str:
    sig = " + ".join(f"{s['block']}({','.join(str(int(v) if float(v).is_integer() else v) for v in s['params'].values())})"
                     for s in c["signals"])
    f = "" if c["filter"] == "none" else f" | {c['filter']}"
    return f"{sig}{f} · {c['rebalance']}"


def neighbours(cands: List[Dict[str, Any]]) -> Dict[int, List[int]]:
    """One step away: the adjacent grid point (same block, filter, rebalance) or the other rebalance."""
    by = {}
    for c in cands:
        by[(tuple(c["blocks"]), c["filter"], c["rebalance"], c["pos"])] = c["id"]
    nb = {}
    for c in cands:
        b, f, rb, i = tuple(c["blocks"]), c["filter"], c["rebalance"], c["pos"]
        keys = [(b, f, rb, i - 1), (b, f, rb, i + 1)] + [(b, f, r2, i) for r2 in ("weekly", "monthly") if r2 != rb]
        nb[c["id"]] = [by[k] for k in keys if k in by]
    return nb


def robust_sharpe(sr2x: Optional[float], own: Optional[float], nb_srs: List[Optional[float]]) -> Optional[float]:
    """min(Sharpe at 2x costs, median Sharpe of {self} U neighbours)."""
    if sr2x is None or own is None:
        return None
    pool = [own] + [x for x in nb_srs if x is not None]
    return float(min(sr2x, float(np.median(pool))))


def _years_positive(net: pd.Series) -> Optional[float]:
    y = net.groupby(net.index.year).sum()
    y = y[net.groupby(net.index.year).size() > 60]
    return float((y > 0).mean()) if len(y) else None


def verdict(r: Dict[str, Any]) -> Dict[str, Any]:
    why = []
    if (r.get("dsr") or 0) < 0.95:
        why.append(f"DSR {100 * (r.get('dsr') or 0):.0f}% < 95%")
    if not r.get("plateau"):
        why.append("lân cận có Sharpe ≤ 0 (đỉnh đơn lẻ)")
    if (r.get("breakeven") or 0) < 2:
        why.append(f"hòa vốn ở phí ×{r.get('breakeven') or 0:.1f} (< ×2)")
    if (r.get("beta_corr") or 0) > 0.7:
        why.append(f"tương quan {r['beta_corr']:.2f} với mua-giữ (chủ yếu là beta)")
    if (r.get("years_pos") or 0) < 0.6:
        why.append(f"chỉ {100 * (r.get('years_pos') or 0):.0f}% số năm có lãi")
    if not why:
        return {"grade": "A", "text": "Đáng test", "why": ["qua cả 4 điều kiện"]}
    if (r.get("rs") or -1) > 0 and (r.get("dsr") or 0) >= 0.5 and len(why) <= 2:
        return {"grade": "B", "text": "Theo dõi", "why": why}
    return {"grade": "C", "text": "Loại", "why": why}


def run(frames: Dict[str, pd.DataFrame], insts: Dict[str, Dict[str, Any]], cands: List[Dict[str, Any]],
        is_end: str, capital: float = 1_000_000, costs: Optional[Dict[str, float]] = None, target: float = 0.10,
        top_k: int = 6, max_corr: float = 0.7, vol_est: str = "ewma") -> Dict[str, Any]:
    costs = costs or {"commission": 2.5, "slippage_ticks": 1.0}
    end = pd.Timestamp(is_end)
    cache: Dict[Any, np.ndarray] = {}

    def runner(src, df):
        k = (src, id(df))
        if k not in cache:
            cache[k] = ws.run_source(src, df)
        return cache[k]

    nets, costs_is, nets_oos, rows = {}, {}, {}, []
    for c in cands:
        P = ws.backtest(frames, insts, c["src"], {"method": "vol_target", "target": target, "vol_est": vol_est}, c["rebalance"],
                        costs, capital, runner)
        g_is, c_is = P["gross"][P.index <= end], P["cost"][P.index <= end]
        net = g_is - c_is
        nets[c["id"]] = net
        costs_is[c["id"]] = c_is
        nets_oos[c["id"]] = (P["gross"] - P["cost"])[P.index > end]
        st, st2 = ws.stats(net, capital), ws.stats(g_is - 2 * c_is, capital)
        rows.append({"id": c["id"], "label": c["label"], "kind": c["kind"], "blocks": c["blocks"],
                     "family": "+".join(sorted({FAMILY[b] for b in c["blocks"]})), "filter": c["filter"],
                     "rebalance": c["rebalance"], "seed": c["seed"], "sharpe": st.get("sharpe"),
                     "sr_daily": st.get("sr_daily"), "days": st.get("days"), "skew": st.get("skew"),
                     "kurt": st.get("kurt"), "max_dd": st.get("max_dd"), "ann_ret": st.get("ann_ret"),
                     "sharpe2x": st2.get("sharpe"),
                     "breakeven": float(g_is.sum() / c_is.sum()) if c_is.sum() > 0 else None,
                     "years_pos": _years_positive(net),
                     "turnover": float(P["turn"][P.index <= end].sum() / max(1e-9, len(net) / 252))})
    M = pd.DataFrame(nets).fillna(0.0).sort_index()
    # buy-and-hold with the same sizing: an always-long variant earns the market's drift, not an edge
    hold_src = "import numpy as np\n\ndef generate_signals(df):\n    return np.ones(len(df))\n"
    PH = ws.backtest(frames, insts, hold_src, {"method": "vol_target", "target": target}, "monthly", costs, capital)
    hold = (PH["gross"] - PH["cost"]).reindex(M.index).fillna(0.0)
    hold_st = ws.stats(hold, capital)
    for r in rows:
        x = M[r["id"]]
        r["beta_corr"] = float(np.corrcoef(x, hold)[0, 1]) if x.std() > 0 and hold.std() > 0 else None
    X = M.to_numpy() / capital
    eff = effective_trials(X, total=len(cands))
    sr0 = eff["sr0_day"] if eff else None
    by_id = {r["id"]: r for r in rows}
    nb = neighbours(cands)
    for r in rows:
        if r["sharpe"] is None:
            r.update(dsr=None, rs=None, plateau=False)
        else:
            r["dsr"] = deflated_sharpe(r["sr_daily"], [], r["days"], r["skew"], r["kurt"], sr0=sr0) if sr0 else None
            nbs = [by_id[j]["sharpe"] for j in nb[r["id"]]]
            r["plateau"] = bool(nbs) and all(x is not None and x > 0 for x in nbs) and r["sharpe"] > 0
            r["rs"] = robust_sharpe(r["sharpe2x"], r["sharpe"], nbs)
        r["verdict"] = verdict(r)
    pbo = pbo_cscv(X, s=16) if X.shape[1] >= 2 else None
    spa = spa_test(X, reps=1000) if X.shape[1] >= 1 else None
    spa_hold = spa_test(X - hold.to_numpy()[:, None] / capital, reps=1000)   # does any variant beat buy-and-hold?

    # diversified short list by robust Sharpe
    ranked = sorted([r for r in rows if r.get("rs") is not None], key=lambda r: -r["rs"])
    C = M.corr().fillna(0.0)
    short = []
    for r in ranked:
        if len(short) >= top_k:
            break
        if all(abs(C.loc[r["id"], s["id"]]) <= max_corr and (r["blocks"], r["filter"]) != (s["blocks"], s["filter"])
               for s in short):
            short.append(r)
    fams = {}
    for r in rows:
        k = (r["family"], r["filter"])
        f = fams.setdefault(k, {"family": r["family"], "filter": r["filter"], "n": 0, "srs": [], "a": 0, "b": 0,
                                "best_rs": None})
        f["n"] += 1
        if r["sharpe"] is not None:
            f["srs"].append(r["sharpe"])
        f["a"] += r["verdict"]["grade"] == "A"
        f["b"] += r["verdict"]["grade"] == "B"
        if r.get("rs") is not None and (f["best_rs"] is None or r["rs"] > f["best_rs"]):
            f["best_rs"] = r["rs"]
    families = [{**{k: v for k, v in f.items() if k != "srs"}, "median_sharpe": float(np.median(f["srs"])) if f["srs"] else None}
                for f in fams.values()]
    C2 = pd.DataFrame(costs_is).reindex(M.index).fillna(0.0).to_numpy() / capital
    from backend.app.core.multitest import stepm
    rw_cash, rw_hold = stepm(X, reps=500), stepm(X - hold.to_numpy()[:, None] / capital, reps=500)
    ids_ = [c["id"] for c in cands]
    romano_wolf = {"vs_cash": [ids_[j] for j in (rw_cash or {}).get("rejected", [])],
                   "vs_hold": [ids_[j] for j in (rw_hold or {}).get("rejected", [])],
                   "steps": [(rw_cash or {}).get("steps"), (rw_hold or {}).get("steps")]}
    character = {}
    from backend.app.core.estimators import character as _char
    for sym, df in frames.items():
        try:
            character[sym] = _char(df[df.index <= end])
        except Exception as e:                                   # a diagnostic must never break the run
            character[sym] = {"error": str(e)}
    selection = selection_checks(X, C2, nb, [c["id"] for c in cands], M.index, hold.to_numpy() / capital)
    details = {str(r["id"]): detail(M[r["id"]], capital, eff["n_eff"] if eff else 1.0, len(cands)) for r in short}
    step = max(1, len(M) // 400)
    curves = {str(s["id"]): [float(v) for v in (M[s["id"]].cumsum() / capital).iloc[::step]] for s in short}
    return {"rows": rows, "short": [s["id"] for s in short], "families": families, "eff": eff, "pbo": pbo, "spa": spa, "spa_hold": spa_hold,
            "hold": {"sharpe": hold_st.get("sharpe")}, "n": len(cands), "is_end": str(end.date()), "dates": [str(d.date()) for d in M.index[::step]],
            "curves": curves, "details": details, "selection": selection, "romano_wolf": romano_wolf, "character": character, "_oos": nets_oos}


def _sr(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = x.mean(axis=0) / sd
    return np.where(np.isfinite(out) & (sd > 0), out, -np.inf)


def rs_pick(X: np.ndarray, C: np.ndarray, nb_idx: List[List[int]], rows) -> int:
    """Robust-Sharpe choice on the given rows only: min(Sharpe at 2x costs, median Sharpe over self + neighbours)."""
    sh, sh2 = _sr(X[rows]), _sr(X[rows] - C[rows])
    rs = np.array([min(sh2[i], float(np.median([sh[i]] + [sh[j] for j in nb_idx[i]]))) for i in range(X.shape[1])])
    return int(np.argmax(rs))


def selection_checks(X: np.ndarray, C: np.ndarray, nb: Dict[int, List[int]], ids: List[int], index: pd.DatetimeIndex,
                     hold: np.ndarray) -> Dict[str, Any]:
    """Validate the SELECTION RULE itself, in-sample only (the out-of-sample stays locked):
    - CPCV (López de Prado 2018 ch. 12): 6 groups, 2 held out, 5 paths; pick by robust Sharpe vs by raw Sharpe on
      the training groups, score on the held-out groups.
    - Walk-forward by calendar year, expanding window (>= 3 years to start): each year is traded with the variant
      picked on all earlier years. Stitched next-year returns of each rule vs buy-and-hold.
    X: T x N daily net returns, C: T x N daily costs (fractions of capital)."""
    from backend.app.core.cpcv import cpcv
    pos = {i: k for k, i in enumerate(ids)}
    nb_idx = [[pos[j] for j in nb[i]] for i in ids]
    out = {}
    try:
        a = cpcv(X, select=lambda m: rs_pick(X, C, nb_idx, m))
        b = cpcv(X)
        out["cpcv"] = {"robust": {k: a[k] for k in ("median_sharpe", "p5_sharpe", "share_positive", "path_sharpes")},
                       "raw": {k: b[k] for k in ("median_sharpe", "p5_sharpe", "share_positive", "path_sharpes")},
                       "paths": a["paths"], "splits": a["splits"]}
    except ValueError as e:
        out["cpcv"] = {"error": str(e)}
    years = sorted(set(index.year))
    yr = np.asarray(index.year)
    wf = {"robust": [], "raw": [], "hold": [], "years": [], "picks": []}
    for y in years[3:]:
        train, test = yr < y, yr == y
        if test.sum() < 60:
            continue
        i_rs, i_raw = rs_pick(X, C, nb_idx, train), int(np.argmax(_sr(X[train])))
        wf["years"].append(int(y)); wf["picks"].append([ids[i_rs], ids[i_raw]])
        wf["robust"].append(X[test, i_rs].tolist()); wf["raw"].append(X[test, i_raw].tolist()); wf["hold"].append(hold[test].tolist())
    summ = {}
    for k in ("robust", "raw", "hold"):
        r = np.concatenate([np.asarray(v) for v in wf[k]]) if wf[k] else np.array([])
        summ[k] = {"sharpe": float(r.mean() / r.std(ddof=1) * math.sqrt(252)) if len(r) > 2 and r.std() > 0 else None,
                   "by_year": [float(np.sum(v)) for v in wf[k]],
                   "curve": np.cumsum(r)[::max(1, len(r) // 300)].tolist() if len(r) else []}
    out["walk_forward"] = {"years": wf["years"], "picks": wf["picks"], **summ}
    return out


def detail(net: pd.Series, capital: float, n_eff: float, total: int) -> Dict[str, Any]:
    """Test-app statistics on one Dev candidate: bootstrap Sharpe interval, Lo (2002) autocorrelation-adjusted
    Sharpe, Harvey-Liu haircut with the search's N_eff, minimum track record, CUSUM edge break; plus drawdown,
    calendar-year returns and rolling one-year Sharpe for the charts. In-sample only."""
    from backend.app.core.confidence import confidence_report
    r = (net / capital).to_numpy()
    days = np.array([int(d.strftime("%Y%m%d")) for d in net.index])
    conf = confidence_report(r, days, n_trials=n_eff, total_trials=total, reps=1000)
    eq = np.cumsum(r)
    dd = eq - np.maximum.accumulate(np.maximum(eq, 0.0))
    yr = net.groupby(net.index.year).sum() / capital
    roll = pd.Series(r, index=net.index).rolling(252)
    rs = (roll.mean() / roll.std() * math.sqrt(252))
    step = max(1, len(r) // 400)
    from backend.app.core.estimators import expected_mdd_driftless
    emdd = expected_mdd_driftless(float(np.std(r, ddof=1)), len(r))
    return {"emdd_driftless": emdd, "conf": {k: conf.get(k) for k in ("sharpe", "sharpe_lo", "sharpe_ci95", "haircut_sharpe", "min_track_record_years",
                                              "enough_data", "years", "edge_break", "n_trials")} if conf else None,
            "dd": [float(x) for x in dd[::step]], "max_dd": float(dd.min()),
            "years": [{"year": int(y), "ret": float(v)} for y, v in yr.items()],
            "roll": [None if not np.isfinite(x) else float(x) for x in rs.to_numpy()[::step]]}


def space_hash(cands, symbols, timeframe, is_end) -> str:
    key = json.dumps({"src": sorted(c["src"] + c["rebalance"] for c in cands), "sym": sorted(symbols), "tf": timeframe,
                      "is_end": is_end}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _ledger_path(h):
    return os.path.join(LEDGER_DIR, h + ".json")


def register(cands, symbols, timeframe, is_end) -> Dict[str, Any]:
    """Pre-registration: the space is written down (with its N) before any result exists."""
    h = space_hash(cands, symbols, timeframe, is_end)
    p = _ledger_path(h)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    led = {"hash": h, "registered_at": time.time(), "n": len(cands), "symbols": sorted(symbols), "timeframe": timeframe,
           "is_end": is_end, "short": None, "frozen_at": None, "oos_views": 0}
    os.makedirs(LEDGER_DIR, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(led, fh)
    return led


def save(led):
    with open(_ledger_path(led["hash"]), "w", encoding="utf-8") as fh:
        json.dump(led, fh)


def oos_for_short(res: Dict[str, Any], led: Dict[str, Any], capital: float) -> Dict[str, Any]:
    """Out-of-sample for the frozen short list only; the first freeze fixes it, later runs cannot change it."""
    led["oos_views"] = led.get("oos_views", 0) + 1
    out = {}
    for i in led["short"]:
        st = ws.stats(res["_oos"][i], capital)
        is_sr = next(r["sharpe"] for r in res["rows"] if r["id"] == i)
        out[str(i)] = {"sharpe": st.get("sharpe"), "days": st.get("days"),
                       "keep": None if st.get("sharpe") is None or not is_sr else bool(st["sharpe"] > 0 and st["sharpe"] >= 0.5 * is_sr)}
    return out
