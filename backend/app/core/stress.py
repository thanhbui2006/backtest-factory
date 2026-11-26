"""Robustness tests added after the platform survey (reports/Thuật toán kiểm tra độ bền.md).

- spp: System Parameter Permutation (Walton 2014). The distribution of a metric over every cell of a grid whose ranges
  were fixed before the run; its median is the estimate for a setting not cherry-picked from the grid, the low
  percentiles the pessimistic view. Neighbouring cells are correlated, so the percentiles are not i.i.d. intervals.
- trade_removal: how much of the result rests on its few biggest winners (practitioner test, no published standard).
  Trades are ranked by return on equity (an R-like size-free measure), not by dollars, which favour late trades when
  sizing compounds.
- best_of_n: the real strategy is the best of N tried configurations, so it is compared with the best of N
  random strategies, not with a typical one (White 2000 Reality Check logic, Aronson / Masters permutation form).
  The random strategies (robustness.random_entries, run through the engine) keep the trade count, sides, holding
  times, exits() levels and costs; only entry times move. p_N = 1 - (1 - p1)^N from R engine runs.
- execution_mc: re-run the backtest with costs scaled up at random, parameters nudged, and trades skipped at random
  (execution perturbation: random slippage and skipped trades). Reported as confidence levels of net profit and drawdown.
- eval_metric: user-written objective from the metrics, parsed with an ast whitelist (never eval).
- matrix_block / wfm_windows: the Walk-Forward Matrix rule (a 3 x 3 block with >= 7 passing cells, its centre is the
  setting to use) and the window sizes of one cell.
"""
import ast
import math
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings

QUANTILES = (5, 25, 50, 75, 95)
SPP_METRICS = ("net_profit", "sharpe_ratio", "profit_factor", "max_drawdown_pct", "total_trades")


# ---------------------------------------------------------------- SPP
def spp(rows: Sequence[Dict[str, Any]], metrics: Sequence[str] = SPP_METRICS) -> Optional[Dict[str, Any]]:
    """rows: the metrics of every grid cell. Undefined values (PF with no losing trade) are left out of that metric."""
    if not rows:
        return None
    out = {}
    for k in metrics:
        v = np.array([r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])], dtype=float)
        if not len(v):
            continue
        best = v.min() if k == "max_drawdown_pct" else v.max()
        out[k] = {"n": int(len(v)), "best": round(float(best), 4),
                  **{f"p{q}": round(float(np.percentile(v, q)), 4) for q in QUANTILES}}
    nets = np.array([r.get("net_profit") or 0.0 for r in rows], dtype=float)
    return {"cells": len(rows), "profitable_pct": round(float(np.mean(nets > 0)) * 100, 2), "metrics": out}


# ---------------------------------------------------------------- top-winner removal
REMOVALS = (("top 1 trade", 1, None), ("top 3 trades", 3, None), ("top 5 trades", 5, None),
            ("top 1%", None, 1.0), ("top 5%", None, 5.0), ("top 10%", None, 10.0))


def _seq_stats(pnl: np.ndarray, roe: np.ndarray, compounding: bool, capital: float) -> Dict[str, Any]:
    if compounding:
        eq = capital * np.cumprod(np.maximum(1.0 + roe / 100.0, 0.0))
        steps = np.diff(np.concatenate(([capital], eq)))
    else:
        steps = pnl
        eq = capital + np.cumsum(pnl)
    eq0 = np.concatenate(([capital], eq))
    peaks = np.maximum.accumulate(eq0)
    win, loss = steps[steps > 0].sum(), -steps[steps < 0].sum()
    n = len(steps)
    sd = steps.std(ddof=1) if n > 1 else 0.0
    return {"trades": n, "net_profit": round(float(eq0[-1] - capital), 2),
            "profit_factor": round(float(win / loss), 3) if loss > 0 else None,
            "expectancy": round(float(steps.mean()), 2) if n else 0.0,
            "t_stat": round(float(steps.mean() / sd * math.sqrt(n)), 2) if sd > 0 else None,
            "max_drawdown": round(float((peaks - eq0).max()), 2)}


def trade_removal(trades: List[Dict[str, Any]], compounding: bool, capital: float = 0.0) -> Optional[Dict[str, Any]]:
    """Results with the biggest winners taken out, the rest kept in their original order."""
    closed = [t for t in trades if not t.get("open")]
    if len(closed) < 5:
        return None
    pnl = np.array([t["pnl"] for t in closed], dtype=float)
    roe = np.array([t["return_on_equity_pct"] for t in closed], dtype=float)
    # the "biggest" winners are measured the way the P&L adds up: return on equity when it compounds, dollars otherwise
    order = np.argsort(-(roe if compounding else pnl), kind="stable")
    base = _seq_stats(pnl, roe, compounding, capital)
    rows = []
    for label, k, pct in REMOVALS:
        k = k if k is not None else max(1, math.ceil(len(closed) * pct / 100.0))
        if k >= len(closed):
            continue
        keep = np.ones(len(closed), bool)
        keep[order[:k]] = False
        rows.append({"removed": label, "trades_removed": int(k), **_seq_stats(pnl[keep], roe[keep], compounding, capital)})
    total = base["net_profit"]
    top = float(pnl[int(np.argmax(pnl))])     # the single best trade in dollars, as the share label says
    five = next((r for r in rows if r["removed"] == "top 5%"), None)
    return {"base": base, "rows": rows,
            "top_trade_share_pct": round(top / total * 100, 2) if total > 0 else None,
            "survives_top5pct": None if five is None else five["net_profit"] > 0}


# ---------------------------------------------------------------- best of N random strategies
SPARSE_TAIL = 10  # rivals at or above the strategy below which the Normal tail replaces the empirical one


def harmonic_mean_p(ps) -> Optional[float]:
    """Harmonic mean p-value (Wilson 2019, PNAS): combines p-values of tests on the same hypothesis that may be
    dependent in any way (they share the same trades), unlike Fisher's method, which assumes independence. Equal
    weights. For small values it is approximately a valid p-value itself."""
    v = [float(p) for p in ps if p is not None]
    if not v:
        return None
    return float(len(v) / sum(1.0 / max(p, 1e-300) for p in v))


def best_of_n(random: Optional[Dict[str, Any]], n_strategies: int) -> Optional[Dict[str, Any]]:
    """random: robustness.random_entries output, R engine runs of random-timed rivals (same trade count, sides,
    holding times, exits() levels and costs), each an independent draw from the null distribution F of net profit.
    The best of N independent rivals beats the strategy with probability 1 - F(a)^N, a = the strategy's net. F(a) is
    estimated with the +1 rule: p1 = (k + 1) / (R + 1), k = rivals at or above a; then p_N = 1 - (1 - p1)^N.
    The real result is the best of N tried configurations, so N = the effective number of trials so far. With few
    runs p1 cannot go below 1 / (R + 1), so a large N needs many runs before it can show significance."""
    if not random:
        return None
    nets = np.asarray(random["nets"], dtype=float)
    r = len(nets)
    if not r:
        return None
    a = float(random["actual_net"])
    k = int(np.sum(nets >= a))
    p1, tail = (k + 1) / (r + 1), "empirical"
    sd = float(nets.std(ddof=1)) if r > 1 else 0.0
    if k < SPARSE_TAIL and sd > 0:
        # Fewer than SPARSE_TAIL rivals reach the strategy: the empirical tail cannot resolve p below 1 / (R + 1),
        # which for the best of N becomes ~N / R and makes any N > R / 20 untestable at 5%. A random-timing net is a
        # sum of many trade P&Ls, close to Normal (CLT), so the tail is read from the fitted Normal instead.
        from scipy.stats import norm
        p1, tail = float(norm.sf((a - nets.mean()) / sd)), "normal"
    n = max(1, int(n_strategies))
    p_n = 1.0 - (1.0 - p1) ** n
    # quantiles of the best of N: F^-1(q^(1/N))
    best_q = lambda q: round(float(np.quantile(nets, q ** (1.0 / n))), 2)
    floor = 1.0 - (1.0 - 1.0 / (r + 1)) ** n  # smallest p this many runs can show
    return {"n_strategies": n, "runs": r, "actual_net": random["actual_net"], "p_single": float(f"{p1:.4g}"), "tail": tail,
            "p_value": float(f"{p_n:.4g}"), "best_of_n_median": best_q(0.5), "best_of_n_p95": best_q(0.95),
            "random_median": random["random_median"], "min_p_possible": round(floor, 4)}


# ---------------------------------------------------------------- execution / parameter Monte Carlo
def jitter_params(params: Dict[str, Any], frac: float, rng: np.random.Generator, keys=None) -> Dict[str, Any]:
    """Each numeric parameter times U(1 - frac, 1 + frac); integers stay integers (at least 1 when they were).
    keys: only these are nudged (the parameters that were fitted); constants such as a tick size stay put."""
    out = {}
    for k, v in params.items():
        if (keys is not None and k not in keys) or isinstance(v, bool) or not isinstance(v, (int, float)) or v == 0:
            out[k] = v
            continue
        x = v * (1.0 + rng.uniform(-frac, frac))
        out[k] = max(1, int(round(x))) if isinstance(v, int) and v >= 1 else (int(round(x)) if isinstance(v, int) else x)
    return out


def _closed_equity_stats(trades, capital: float) -> Dict[str, float]:
    pnl = np.array([t["pnl"] for t in trades], dtype=float)
    eq = capital + np.concatenate(([0.0], np.cumsum(pnl)))
    dead = np.flatnonzero(eq <= 0)
    if dead.size:  # ruin is absorbing: once the account is empty it stays at 0 (as monte_carlo's paths)
        eq[dead[0]:] = 0.0
    peaks = np.maximum.accumulate(eq)
    dd = (peaks - eq) / np.where(peaks > 0, peaks, 1.0) * 100.0
    win, loss = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {"net_profit": float(pnl.sum()), "max_drawdown_pct": float(dd.max()),
            "profit_factor": float(win / loss) if loss > 0 else math.nan, "trades": len(pnl)}


def execution_mc(df, signal_fn: Callable, settings: StrategySettings, params: Optional[Dict[str, Any]] = None,
                 sims: int = 200, cost_max: float = 2.0, jitter: float = 0.10, skip_p: float = 0.05, seed: int = 0,
                 intrabar=None, jitter_keys=None) -> Dict[str, Any]:
    """Each simulation: commission and slippage x U(1, cost_max), every numeric parameter x U(1 - jitter, 1 + jitter),
    then each closed trade dropped with probability skip_p (independent draws). Net and drawdown are measured on
    closed-trade equity in every run, the original included, so they compare like for like.
    Pass rule (fixed beforehand): 5th percentile net >= half the original net, 95th percentile drawdown <= 1.5x the
    original drawdown."""
    base_params = dict(getattr(signal_fn, "parameters", {}) or {}, **(params or {}))
    s0 = settings.to_dict()
    capital = float(s0["initial_capital"])
    orig_trades = [t for t in StrategyEngine(settings).run(df, signal_fn(df.copy(), **base_params), intrabar)["trades"]
                   if not t["open"]]
    orig = _closed_equity_stats(orig_trades, capital) if orig_trades else None
    if not orig:
        raise ValueError("The strategy made no closed trade")
    rng = np.random.default_rng(seed)
    rows, failed = [], 0
    for _ in range(sims):
        mult = rng.uniform(1.0, cost_max)
        p = jitter_params(base_params, jitter, rng, jitter_keys) if jitter > 0 else base_params
        s = StrategySettings(**dict(s0, commission_value=s0["commission_value"] * mult,
                                    slippage_value=s0["slippage_value"] * mult))
        try:
            tr = [t for t in StrategyEngine(s).run(df, signal_fn(df.copy(), **p), intrabar)["trades"] if not t["open"]]
        except Exception:
            failed += 1
            continue
        kept = [t for t in tr if rng.random() >= skip_p]
        rows.append(_closed_equity_stats(kept, capital) if kept else
                    {"net_profit": 0.0, "max_drawdown_pct": 0.0, "profit_factor": math.nan, "trades": 0})
    if not rows:
        raise ValueError("The strategy failed in every simulation")
    def pct(k):
        v = np.array([r[k] for r in rows], dtype=float)
        v = v[np.isfinite(v)]  # PF is undefined in a run without a losing trade
        return {f"p{q}": round(float(np.percentile(v, q)), 2) if len(v) else None for q in QUANTILES}
    nets = np.array([r["net_profit"] for r in rows])
    dds = np.array([r["max_drawdown_pct"] for r in rows])
    p5, dd95 = float(np.percentile(nets, 5)), float(np.percentile(dds, 95))
    ok = orig["net_profit"] > 0 and p5 >= 0.5 * orig["net_profit"] and dd95 <= 1.5 * max(orig["max_drawdown_pct"], 1e-9)
    nudged = sorted(k for k, v in base_params.items() if (jitter_keys is None or k in jitter_keys)
                    and isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0) if jitter > 0 else []
    return {"sims": len(rows), "failed": failed, "cost_max": cost_max, "jitter": jitter, "skip_p": skip_p,
            "nudged": nudged,
            "original": {k: (None if isinstance(v, float) and math.isnan(v) else round(v, 2)) for k, v in orig.items()},
            "net_profit": pct("net_profit"), "max_drawdown_pct": pct("max_drawdown_pct"), "profit_factor": pct("profit_factor"),
            "profitable_pct": round(float(np.mean(nets > 0)) * 100, 1),
            # net profit you can expect to beat with this confidence = the (100 - c)th percentile
            "confidence": [{"confidence": c, "net_profit": round(float(np.percentile(nets, 100 - c)), 2),
                            "max_drawdown_pct": round(float(np.percentile(dds, c)), 2)} for c in (50, 75, 90, 95, 99)],
            "pass": bool(ok)}


# ---------------------------------------------------------------- custom objective
_FUNCS = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "log": math.log, "exp": math.exp}
_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.IfExp, ast.Call, ast.Name, ast.Load,
          ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd, ast.Not,
          ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq, ast.And, ast.Or)


def check_metric(expr: str) -> ast.Expression:
    """Parse and allow only arithmetic, comparisons, if-else and min/max/abs/sqrt/log/exp on metric names."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Formula: {e.msg}") from None
    for node in ast.walk(tree):
        if not isinstance(node, _NODES):
            raise ValueError(f"Formula: {type(node).__name__} is not allowed")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords):
            raise ValueError("Formula: only min, max, abs, sqrt, log, exp can be called")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError("Formula: only numbers are allowed as constants")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Formula: names cannot start with _")
    return tree


def eval_metric(expr: str, m: Dict[str, Any]) -> float:
    """Value of the formula on one result. A missing metric, a division by zero or a math error gives -inf, so that
    result ranks last instead of stopping the search."""
    tree = check_metric(expr)
    env = {k: (math.nan if v is None else float(v)) for k, v in m.items()
           if isinstance(v, (int, float, type(None))) and not isinstance(v, bool)}
    env.update(_FUNCS)
    for node in ast.walk(tree):  # float arithmetic only: 2**2**40 overflows at once instead of hanging
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            node.value = float(node.value)
    try:
        v = eval(compile(tree, "<metric>", "eval"), {"__builtins__": {}}, env)  # tree checked above: no attributes,
    except (ZeroDivisionError, ValueError, OverflowError, NameError, TypeError):  # subscripts, lambdas or imports
        return -math.inf
    v = float(v)
    return v if math.isfinite(v) else -math.inf


# ---------------------------------------------------------------- Walk-Forward Matrix
def wfm_windows(total_days: float, runs: int, oos_pct: float):
    """Rolling windows of one cell: runs out-of-sample steps of oos_pct% of each IS + OOS window, covering the span.
    With W = IS + OOS and OOS = p W: total = IS + runs x OOS = W (1 - p + runs p)."""
    if runs < 1 or not 0 < oos_pct < 100:
        raise ValueError(f"walk-forward matrix needs runs >= 1 and 0 < OOS % < 100 (got {runs}, {oos_pct})")
    p = oos_pct / 100.0
    w = total_days / (1.0 - p + runs * p)
    return int(round(w * (1 - p))), max(1, int(round(w * p)))


def matrix_block(passed: np.ndarray, need: int = 7) -> Dict[str, Any]:
    """Best 3 x 3 block of passing cells; its centre is the recommended (runs, OOS %) setting."""
    g = np.asarray(passed, dtype=int)
    best, centre = -1, None
    for i in range(g.shape[0] - 2):
        for j in range(g.shape[1] - 2):
            k = int(g[i:i + 3, j:j + 3].sum())
            if k > best:
                best, centre = k, (i + 1, j + 1)
    return {"best_block_passes": best, "centre": centre, "robust": best >= need,
            "passed_cells_pct": round(float(g.mean()) * 100, 1) if g.size else 0.0}


# ---------------------------------------------------------------- edge against luck
def edge_evidence(equity: np.ndarray, trade_day: np.ndarray, capital: float, n_trials: float,
                  best: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Two dependent answers to "is this more than the best of N no-edge tries?", combined.
    - Deflated Sharpe (Bailey & Lopez de Prado 2014) of the daily returns: the benchmark is the expected best daily
      Sharpe of N no-edge strategies, E[max of N standard Normals] / sqrt(T) (each no-edge estimate is ~N(0, 1/T)).
      N = 1 makes it the Probabilistic Sharpe against 0.
    - best: best_of_n, the best of N random-timing rivals run through the engine.
    p_combined = harmonic mean of (1 - DSR, best-of-N p) (Wilson 2019)."""
    from backend.app.core.confidence import daily_returns, days_per_year
    from backend.app.core.metrics import _moments, deflated_sharpe, expected_max_normal
    r = daily_returns(equity, trade_day, capital)
    n = max(1.0, float(n_trials))
    out = {"n_trials": round(n, 1), "days": int(len(r)), "dsr_pct": None, "sr0_ann": None, "skew": None, "kurtosis": None}
    if len(r) >= 20 and r.std() > 1e-12:
        sr = float(r.mean() / r.std())
        skew, kurt = _moments(r)
        sr0 = expected_max_normal(n) / math.sqrt(len(r)) if n > 1 else 0.0
        dsr = deflated_sharpe(sr, [], len(r), skew, kurt, n_trials=n, sr0=sr0)
        if dsr is not None:
            dpy = math.sqrt(days_per_year(np.unique(trade_day)))
            out.update(dsr_pct=round(dsr * 100, 2), sr0_ann=round(sr0 * dpy, 3), sharpe_ann=round(sr * dpy, 3),
                       skew=round(skew, 3), kurtosis=round(kurt, 3))
    p_dsr = None if out["dsr_pct"] is None else max(1.0 - out["dsr_pct"] / 100.0, 1e-12)
    out["p_dsr"] = p_dsr
    out["p_best_of_n"] = best["p_value"] if best else None
    out["p_combined"] = harmonic_mean_p([p_dsr, out["p_best_of_n"]])
    return out
