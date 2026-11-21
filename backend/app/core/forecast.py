"""What to expect live, and when to call the strategy broken.

Links three parts that already exist: the edge left after the luck of the search (confidence.edge_factor), the
stationary bootstrap (Politis & Romano 1994) and the drawdown closed forms of Bailey & Lopez de Prado (2014),
"Stop-outs under serial correlation and the triple penance rule".

- live_forecast: future daily P&L paths drawn by stationary bootstrap of the backtest's daily P&L (keeps fat tails and
  short-range dependence), with the mean scaled by the edge factor: same scatter, smaller average, because the
  backtest mean is inflated by selection. Gives the P&L and max drawdown distribution over the horizon and the
  tripwires: the 5% and 1% bands of cumulative P&L at fixed checkpoints. A live account below the 1% band at a
  checkpoint is very unlikely if the edge is what the haircut says: stop and re-test (a pre-registered control chart,
  the same idea as Walton's short-run SPP bands).
- penance: closed forms for i.i.d. Normal P&L with mean mu > 0, sd sigma per day, at confidence a (z = z_a):
  MaxDD_a = (z sigma)^2 / (4 mu), reached after (z sigma / (2 mu))^2 days; MaxTuW_a = (z sigma / mu)^2 days, four
  times as long: recovering takes three times as long as falling (the triple penance). MaxDD_a is the a-quantile of
  the loss from a fresh peak at its worst single horizon, max_t (z sigma sqrt(t) - mu t); the path maximum drawdown
  (the quantile of a max over t) is larger, so the bootstrap's max_dd is the number to plan with, the closed form a
  floor and a check of the bootstrap.
"""
import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.stats import norm

from backend.app.core.timeseries import cusum_break, optimal_block

CHECKPOINTS = (21, 63, 126, 252, 504)
QUANTILES = (1, 5, 25, 50, 75, 95, 99)


def penance(mu: float, sd: float, confidence: float = 0.95) -> Optional[Dict[str, float]]:
    if mu <= 0 or sd <= 0:
        return None  # without a positive mean the drawdown has no finite bound
    z = norm.ppf(confidence)
    return {"confidence": confidence, "max_dd": (z * sd) ** 2 / (4 * mu),
            "days_to_max_dd": (z * sd / (2 * mu)) ** 2, "max_tuw_days": (z * sd / mu) ** 2}


def _bootstrap_paths(x: np.ndarray, sims: int, horizon: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """sims x horizon draws, in order: blocks of geometric length (mean `block`) from random starts, wrapping."""
    t = len(x)
    new = rng.random((sims, horizon)) < 1.0 / block
    new[:, 0] = True
    starts = rng.integers(0, t, size=(sims, horizon))
    pos = np.arange(horizon)
    seg = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    idx = (np.take_along_axis(starts, seg, axis=1) + (pos - seg)) % t
    return x[idx]


def live_forecast(daily_pnl: np.ndarray, edge_factor: float, horizon: int = 252, sims: int = 2000,
                  seed: int = 0, check_break: bool = True) -> Optional[Dict[str, Any]]:
    """daily_pnl: dollar P&L of each trade day (fixed-size view: dollars do not compound). edge_factor in [0, 1]."""
    x = np.asarray(daily_pnl, dtype=float)
    if len(x) < 60:
        return None
    k = min(max(float(edge_factor), 0.0), 1.0)
    mu = x.mean()
    adj = x - mu * (1.0 - k) if mu > 0 else x  # no positive edge: nothing to take off
    block = optimal_block(x)  # Politis-White: as long as the days are dependent, not a fixed n^(1/3)
    paths = np.cumsum(_bootstrap_paths(adj, sims, horizon, block, np.random.default_rng(seed)), axis=1)
    final = paths[:, -1]
    peaks = np.maximum.accumulate(np.concatenate((np.zeros((sims, 1)), paths), axis=1), axis=1)[:, 1:]
    max_dd = (peaks - paths).max(axis=1)
    q = lambda v: {f"p{p}": round(float(np.percentile(v, p)), 2) for p in QUANTILES}
    days = [d for d in CHECKPOINTS if d <= horizon]
    sd = float(adj.std(ddof=1))
    pen = penance(float(adj.mean()), sd, 0.95)
    pen99 = penance(float(adj.mean()), sd, 0.99)
    return {
        "horizon_days": horizon, "sims": sims, "edge_factor": round(k, 3), "block": block,
        "history_days": int(len(x)), "mean_day": round(float(adj.mean()), 2), "sd_day": round(sd, 2),
        "pnl": q(final), "prob_loss_pct": round(float(np.mean(final < 0)) * 100, 2),
        "max_dd": q(max_dd),
        "tripwires": [{"day": d, **{f"p{p}": round(float(np.percentile(paths[:, d - 1], p)), 2) for p in (1, 5, 50)}}
                      for d in days],
        "dd_tripwire_95": round(float(np.percentile(max_dd, 95)), 2),
        "dd_tripwire_99": round(float(np.percentile(max_dd, 99)), 2),
        "penance": None if pen is None else {k2: round(v, 2) for k2, v in pen.items()},
        "penance_99": None if pen99 is None else {k2: round(v, 2) for k2, v in pen99.items()},
        "fan": _fan(paths, horizon),
        "break": None, "post_break": None,
    } | _break_view(x, edge_factor, horizon, sims, seed, check_break)


MIN_SEGMENT = 60  # days after a break needed to say anything about the new regime


def _break_view(x: np.ndarray, edge_factor: float, horizon: int, sims: int, seed: int, check: bool) -> Dict[str, Any]:
    """OLS-CUSUM test of a constant daily mean. When the mean broke (p < 5%) and enough days follow, the same forecast
    from the days after the break is shown beside the full-history one: if the edge changed, the recent regime is the
    better guide, and the full history overstates (or understates) it."""
    if not check:
        return {}
    br = cusum_break(x)
    if br is None:
        return {}
    out = {"break": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in br.items()}}
    k = br["break_index"]
    if br["p_value"] < 0.05 and len(x) - k >= MIN_SEGMENT:
        out["post_break"] = live_forecast(x[k:], edge_factor, horizon, sims, seed, check_break=False)
    return out


def _fan(paths: np.ndarray, horizon: int) -> Dict[str, Any]:
    cols = sorted(set(list(range(0, horizon, max(1, horizon // 60))) + [horizon - 1]))
    sub = paths[:, cols]
    return {"x": [c + 1 for c in cols], **{f"p{p}": np.round(np.percentile(sub, p, axis=0), 2).tolist() for p in (5, 50, 95)}}


def check_live(fc: Dict[str, Any], day: int, cum_pnl: float, max_dd: Optional[float] = None) -> Dict[str, Any]:
    """Where a live account stands against the pre-registered bands: the latest checkpoint reached."""
    rows = [r for r in fc["tripwires"] if r["day"] <= day] or fc["tripwires"][:1]
    r = rows[-1]
    status = "broken" if cum_pnl < r["p1"] else "warning" if cum_pnl < r["p5"] else "on track"
    if max_dd is not None and max_dd > fc["dd_tripwire_99"]:
        status = "broken"
    return {"checkpoint": r["day"], "status": status, "band": r}
