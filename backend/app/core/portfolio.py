"""Combine single-symbol backtests into one account (Portfolio tab).

Each symbol keeps the sizing it was backtested with; its daily P&L (end-of-trade-day equity minus its starting
capital) is summed into one account. Days a symbol has no bar carry its last equity (no P&L that day).
Margin interaction between symbols is not modelled: a loss on one symbol never forces a smaller size on another.

Allocation (optional) multiplies each backtest's daily P&L by a size multiple. A multiple is decided from the P&L of
completed days only, at the end of a rebalance period, and applies from the next day. Scaling P&L assumes size can
be scaled linearly: fractions of a contract are not rounded and the extra market impact of a larger size is ignored.
Limits (max multiple, max gross) are applied whenever multiples are set. Multiples stay 1 until lookback_days exist.
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app.core.confidence import days_per_year

TRADING_DAYS = 252


def _drawdown(equity: np.ndarray, start: Optional[float] = None):
    """start: the capital before the first day; it is the first peak, so a loss on day one is a drawdown."""
    peak = np.maximum.accumulate(equity if start is None else np.maximum(equity, start))
    dd = peak - equity
    k = int(np.argmax(dd)) if len(dd) else 0
    return float(dd[k]) if len(dd) else 0.0, float(dd[k] / peak[k] * 100) if len(dd) and peak[k] > 0 else 0.0


def _sharpe(daily_pnl: np.ndarray, capital: float, dpy: float = TRADING_DAYS) -> float:
    r = daily_pnl / capital
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * np.sqrt(dpy)) if sd > 0 else 0.0


def _risk_parity(cov: np.ndarray, iters: int = 1000, tol: float = 1e-12) -> np.ndarray:
    """Equal risk contribution long-only weights (sum 1), cyclical coordinate descent (Griveau-Billion et al. 2013):
    w_i solves s_ii w_i^2 + c_i w_i - b = 0 with c_i the covariance with the rest. Stays positive and converges
    with negative correlations too."""
    n = len(cov)
    w = np.ones(n) / n
    b = 1.0 / n
    for _ in range(iters):
        prev = w.copy()
        for i in range(n):
            c = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-c + np.sqrt(c * c + 4.0 * cov[i, i] * b)) / (2.0 * cov[i, i])
        if np.abs(w - prev).max() < tol * max(w.max(), 1e-300):
            break
    return w / w.sum()


def _period_ends(days: np.ndarray, rebalance: str) -> np.ndarray:
    """Index of the last available day of each week / month / quarter (never the last day of the data)."""
    d = pd.to_datetime(days.astype(str), format="%Y%m%d")
    key = {"weekly": d.to_period("W"), "monthly": d.to_period("M"), "quarterly": d.to_period("Q")}[rebalance]
    return np.flatnonzero(key[1:] != key[:-1])


def allocation_multiples(pnl: np.ndarray, days: np.ndarray, capital: float, weighting: str = "as_backtested",
                         rebalance: str = "monthly", lookback: int = 60, vol_target_pct: float = 0.0,
                         max_multiplier: float = 3.0, max_gross: float = 0.0) -> np.ndarray:
    """pnl: assets x days of daily P&L at the backtested size. Returns the same shape of size multiples; the multiple
    of day t depends only on pnl[:, :s] for the last rebalance day s - 1 < t."""
    k, t = pnl.shape
    out = np.ones((k, t))
    if weighting == "as_backtested" and not vol_target_pct and not max_gross and max_multiplier >= 1.0:
        return out  # nothing to do: exactly the backtests as run
    def limit(w: np.ndarray) -> np.ndarray:
        w = np.minimum(w, max_multiplier)
        gross = float(w.sum())
        return w * max_gross / gross if max_gross and gross > max_gross else w

    cur = limit(np.ones(k))
    start = 0
    for e in _period_ends(days, rebalance):
        out[:, start:e + 1] = cur[:, None]
        start = e + 1
        window = pnl[:, max(0, e + 1 - lookback):e + 1]
        if e + 1 < lookback:
            continue
        cov = np.atleast_2d(np.cov(window))
        vol = np.sqrt(np.maximum(np.diag(cov), 0.0))
        live = vol > 0
        w = np.ones(k)
        if weighting != "as_backtested":
            w = np.zeros(k)  # a backtest with no P&L in the window has no risk to size: it gets none until it trades
            if live.any():
                if weighting == "inverse_vol":
                    w[live] = 1.0 / vol[live]
                else:
                    w[live] = _risk_parity(cov[np.ix_(live, live)])
                # scaled so the total risk equals that of the backtests as run
                base = float(np.sqrt(np.ones(k) @ cov @ np.ones(k)))
                risk = float(np.sqrt(w @ cov @ w))
                w = w * base / risk if risk > 0 else np.ones(k)
        if vol_target_pct:
            risk = float(np.sqrt(w @ cov @ w)) * np.sqrt(days_per_year(days))
            if risk > 0:
                w = w * (vol_target_pct / 100.0 * capital) / risk
        cur = limit(w)
    out[:, start:] = cur[:, None]
    return out


def combine(assets: List[Dict[str, Any]], capital: float, weighting: str = "as_backtested", rebalance: str = "monthly",
            lookback: int = 60, vol_target_pct: float = 0.0, max_multiplier: float = 3.0,
            max_gross: float = 0.0) -> Dict[str, Any]:
    """assets: [{name, initial_capital, days: [yyyymmdd...], equity: [end-of-day equity...]}]"""
    if len(assets) < 2:
        raise ValueError("A portfolio needs at least two backtests")
    days = np.array(sorted({d for a in assets for d in a["days"]}), dtype=np.int64)
    pnl = np.zeros((len(assets), len(days)))
    for k, a in enumerate(assets):
        d = np.asarray(a["days"], dtype=np.int64)
        e = np.asarray(a["equity"], dtype=float) - float(a["initial_capital"])
        if len(d) != len(e) or np.any(np.diff(d) <= 0):
            raise ValueError(f"{a['name']}: days must be increasing and match the equity values")
        pos = np.searchsorted(d, days, side="right") - 1  # last known day at or before each portfolio day
        pnl[k] = np.where(pos >= 0, e[np.maximum(pos, 0)], 0.0)
    raw_daily = np.diff(np.concatenate((np.zeros((len(assets), 1)), pnl), axis=1), axis=1)
    multiples = allocation_multiples(raw_daily, days, capital, weighting, rebalance, lookback, vol_target_pct,
                                     max_multiplier, max_gross)
    if not np.all(multiples == 1.0):
        pnl = np.cumsum(raw_daily * multiples, axis=1)
    total = capital + pnl.sum(axis=0)
    daily = np.diff(np.concatenate(([0.0], pnl.sum(axis=0))))
    per_daily = np.diff(np.concatenate((np.zeros((len(assets), 1)), pnl), axis=1), axis=1)
    dd, dd_pct = _drawdown(total, capital)
    dpy = days_per_year(days)  # observed trade days per year: ~252 futures, ~365 crypto
    net = float(total[-1] - capital)
    rows = []
    for k, a in enumerate(assets):
        a_dd, _ = _drawdown(capital + pnl[k], capital)
        rows.append({"name": a["name"], "last_multiple": round(float(multiples[k, -1]), 3),
                     "avg_multiple": round(float(multiples[k].mean()), 3), "net_profit": round(float(pnl[k, -1]), 2),
                     "share_of_profit_pct": round(float(pnl[k, -1]) / net * 100, 1) if net else None,
                     "max_drawdown": round(a_dd, 2), "sharpe": round(_sharpe(per_daily[k], capital, dpy), 2)})
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(per_daily)
    corr = [[None if not np.isfinite(v) else round(float(v), 2) for v in row] for row in np.atleast_2d(corr)]
    sum_dd = sum(r["max_drawdown"] for r in rows)
    broke = np.flatnonzero(total <= 0)
    return {
        "capital": capital, "days": days.tolist(), "equity": np.round(total, 2).tolist(),
        "assets_pnl": np.round(pnl, 2).tolist(),
        "metrics": {"net_profit": round(net, 2), "return_pct": round(net / capital * 100, 2),
                    "max_drawdown": round(dd, 2), "max_drawdown_pct": round(dd_pct, 2),
                    "sharpe": round(_sharpe(daily, capital, dpy), 2),
                    "profitable_days_pct": round(float((daily > 0).sum() / max(1, (daily != 0).sum()) * 100), 1),
                    "sum_of_asset_drawdowns": round(sum_dd, 2),
                    "diversification_ratio": round(sum_dd / dd, 2) if dd else None},
        "assets": rows, "correlation": corr, "ml": portfolio_ml(per_daily, [a["name"] for a in assets]),
        "health": _health(per_daily, [a["name"] for a in assets]),
        "ruined_day": int(days[broke[0]]) if len(broke) else None,  # combined equity <= 0: the account was gone
    }


def _health(per_daily, names):
    try:
        from backend.app.core.strategy_health import portfolio_health
        return portfolio_health(per_daily, names)
    except Exception as e:  # a diagnostic must not break the portfolio
        return {"error": str(e)}


def portfolio_ml(per_daily: np.ndarray, names: List[str]) -> Optional[Dict[str, Any]]:
    """Machine-learning view of how the backtests combine (reports/Học máy cho Optimize và Portfolio.md).
    PCA on the correlation of the assets' daily P&L: explained variance and the effective number of independent bets
    (Meucci 2009: exp of the entropy of the eigenvalue shares). Linear regression of each asset's daily P&L on the
    portfolio's: the slope cov(x_i, P) / var(P) is the asset's share of portfolio risk (the shares sum to 1).
    k-means on the correlation rows, k = number of eigenvalues above 1 (Kaiser): groups of assets that move together. k-NN (nearest neighbour in the correlation
    distance d = sqrt(2 (1 - rho))): each asset's most redundant partner."""
    from sklearn.cluster import KMeans
    X = np.asarray(per_daily, float)
    live = X.std(axis=1) > 0
    n = int(live.sum())
    if n < 2 or X.shape[1] < 30:
        return None
    X, nm = X[live], [m for m, k in zip(names, live) if k]
    C = np.corrcoef(X)
    lam, vec = np.linalg.eigh(C)
    lam, vec = np.clip(lam[::-1], 0, None), vec[:, ::-1]
    p = lam / lam.sum()
    pnz = p[p > 0]
    P = X.sum(axis=0)
    vp = P.var()
    risk = [float(np.cov(x, P, bias=True)[0, 1] / vp) if vp > 0 else None for x in X]
    out: Dict[str, Any] = {"names": nm, "explained": [float(v) for v in p], "enb": float(np.exp(-(pnz * np.log(pnz)).sum())),
                           "pc1": [float(v) for v in vec[:, 0] * np.sign(vec[:, 0].sum() or 1)],
                           "risk_share": risk, "avg_corr": float((C.sum() - n) / (n * (n - 1)))}
    D = np.sqrt(np.clip(2 * (1 - C), 0, None))
    np.fill_diagonal(D, np.inf)
    out["nearest"] = [{"asset": nm[i], "partner": nm[int(np.argmin(D[i]))], "corr": float(C[i, int(np.argmin(D[i]))])} for i in range(n)]
    k = int(min(n - 1, max(1, (lam > 1).sum())))      # Kaiser: one group per eigenvalue above 1
    out["n_groups"] = k
    if n >= 3 and k >= 2:
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(C)
        out["groups"] = [[nm[i] for i in range(n) if lab[i] == g] for g in range(k)]
    return out
