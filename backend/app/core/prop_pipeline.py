"""Steps 3, 6 and 7 of the Dev process (docs/dev-redesign-plan.md, 8-step table).

edge_scan      step 3: the raw edge before any rule. Enter at a bar's open, exit at its close, no stop or target;
               mean move in points per bucket (NY hour, weekday, volatility tercile of the previous bar's ATR).
               t = mean / (sd / sqrt(n)); Benjamini-Hochberg (1995) at 5% across every bucket tested, so scanning
               ~35 buckets does not hand out ~2 false edges. An edge must also beat the round-trip cost in points.
oos_check      step 6: the one look at the sealed period, judged on fixed rules written before looking.
portfolio_risk step 7: daily P&L correlation of the survivors, the combined book, and a risk-per-trade sweep through
               the prop simulator (block bootstrap of days): Eval pass %, days to pass, Funded 60-day survival.
"""
import math
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm


def _bh(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, n + 1) / n
    k = np.max(np.flatnonzero(ok)) + 1 if ok.any() else 0
    out = np.zeros(n, dtype=bool)
    out[order[:k]] = True
    return out


def edge_scan(df: pd.DataFrame, cost_pts: float) -> Dict[str, Any]:
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = pd.to_datetime(df["timestamp"].astype(str))
    move = c - o
    pc = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr_prev = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().shift(1).to_numpy()
    terc = pd.qcut(atr_prev, 3, labels=["low", "mid", "high"]) if np.isfinite(atr_prev).sum() > 30 else None
    dims = {"hour": t.dt.hour.to_numpy(), "weekday": t.dt.dayofweek.to_numpy(),
            "vol": np.asarray(terc, dtype=object) if terc is not None else np.full(len(df), "all", dtype=object)}
    rows = []
    for dim, key in dims.items():
        s = pd.DataFrame({"k": key, "x": move}).dropna().groupby("k")["x"]
        for b, g in s:
            n, mu, sd = len(g), float(g.mean()), float(g.std())
            if n < 30 or not sd > 0:
                continue
            z = mu / (sd / math.sqrt(n))
            rows.append({"dim": dim, "bucket": b.item() if hasattr(b, "item") else b, "n": n, "mean_pts": round(mu, 4),
                         "t": round(z, 2), "p": float(2 * norm.sf(abs(z))), "beats_cost": abs(mu) > cost_pts})
    sig = _bh(np.array([r["p"] for r in rows])) if rows else []
    for r, s_ in zip(rows, sig):
        r["significant"] = bool(s_)
    by = {d: [r for r in rows if r["dim"] == d] for d in dims}
    hits = [r for r in rows if r["significant"] and r["beats_cost"]]
    return {"cost_pts": cost_pts, "tests": len(rows), "by": by, "hits": hits,
            "verdict": "edge" if hits else "no edge"}


def oos_check(is_m: Dict[str, float], oos_m: Dict[str, float], cost: float) -> Dict[str, Any]:
    """is_m / oos_m: net, trades, avg (net per trade, $), pf, win (0-1). cost = round-trip $ per trade."""
    crit = [
        ("OOS net profit > 0 (equity keeps rising)", oos_m["net"] > 0, f"{oos_m['net']:+,.0f}"),
        ("OOS avg trade ≥ 50% of IS and > cost", oos_m["avg"] >= 0.5 * is_m["avg"] and oos_m["avg"] > cost,
         f"{oos_m['avg']:.2f} vs IS {is_m['avg']:.2f}, cost {cost:.2f}"),
        ("OOS profit factor ≥ 1 and ≥ 80% of IS", oos_m["pf"] >= 1.0 and oos_m["pf"] >= 0.8 * is_m["pf"],
         f"{oos_m['pf']:.2f} vs IS {is_m['pf']:.2f}"),
        ("Win rate drops ≤ 10 points", is_m["win"] - oos_m["win"] <= 0.10,
         f"{oos_m['win'] * 100:.1f}% vs IS {is_m['win'] * 100:.1f}%"),
    ]
    out = [{"name": n, "pass": bool(p), "detail": d} for n, p, d in crit]
    return {"criteria": out, "pass": all(c["pass"] for c in out)}


def trade_stats(trades) -> Dict[str, float]:
    p = np.array([t["pnl"] for t in trades if not t.get("open")], dtype=float)
    if not len(p):
        return {"net": 0.0, "trades": 0, "avg": 0.0, "pf": 0.0, "win": 0.0}
    gl = -p[p < 0].sum()
    return {"net": float(p.sum()), "trades": int(len(p)), "avg": float(p.mean()),
            "pf": float(p[p > 0].sum() / gl) if gl > 0 else float("inf"), "win": float((p > 0).mean())}


def portfolio_risk(daily: Dict[str, pd.Series], base_risk: float, risks: Sequence[float] = (100, 150, 200, 300, 400, 600),
                   plan: str = "topstep_50k", n_sims: int = 1000) -> Dict[str, Any]:
    """daily: name -> daily $ P&L at base_risk per trade. Combined book = sum (each strategy keeps its own risk)."""
    from backend.app.core.prop_firm import PLANS, PropRules, prop_firm_monte_carlo
    D = pd.DataFrame(daily).fillna(0.0)
    corr = np.nan_to_num(np.corrcoef(D.to_numpy().T)) if D.shape[1] > 1 else np.ones((1, 1))
    book = D.sum(axis=1).to_numpy()
    days = [[(float(x), min(float(x), 0.0), max(float(x), 0.0))] for x in book]  # day level: no intraday path
    rules = PLANS[plan]["rules"]
    scales = [r / base_risk for r in risks]
    ev = prop_firm_monte_carlo(days, PropRules(**rules), contracts=scales, n_sims=n_sims)["by_contracts"]
    fr = PropRules(**{**rules, "profit_target": 1e12, "max_days": 60, "consistency_pct": None, "min_days": 0})
    fu = prop_firm_monte_carlo(days, fr, contracts=scales, n_sims=n_sims)["by_contracts"]
    rng = np.random.default_rng(0)
    sweep = []
    for r, s, e, f in zip(risks, scales, ev, fu):
        paths = rng.choice(book * s, size=(n_sims, 60))
        eq = np.cumsum(paths, axis=1)
        dd = (np.maximum.accumulate(np.maximum(eq, 0), axis=1) - eq).max(axis=1)
        sweep.append({"risk_usd": r, "eval_pass_pct": e["pass_pct"], "eval_days": e["median_days_to_pass"],
                      "funded_60d_survival_pct": round(100.0 - f["fail_pct"], 2), "p95_dd_60d": round(float(np.percentile(dd, 95)), 0)})
    ok = [x for x in sweep if x["funded_60d_survival_pct"] >= 85]
    return {"names": list(D.columns), "corr": np.round(corr, 3).tolist(),
            "max_abs_corr": round(float(np.max(np.abs(corr - np.eye(len(corr))))), 3) if len(corr) > 1 else 0.0,
            "book_sharpe": round(float(book.mean() / book.std() * math.sqrt(252)), 3) if book.std() > 0 else None,
            "sweep": sweep, "pick": max(ok, key=lambda x: x["eval_pass_pct"]) if ok else None}
