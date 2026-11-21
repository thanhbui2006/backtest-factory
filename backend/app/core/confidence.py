"""How much a backtest's Sharpe can be trusted, from its daily returns.

- Interval: stationary bootstrap (Politis & Romano 1994), keeps fat tails and short-range dependence.
- MinTRL: track record needed for PSR > 95% against a true Sharpe of 0 (Bailey & Lopez de Prado 2012, eq. 13).
- Haircut: the Sharpe left after correcting its p-value for the number of trials (Harvey & Liu 2015, Bonferroni).
  Bonferroni assumes independent trials, so the registry's effective count is used: near-identical grid cells
  are not separate discoveries.
- Trend: is the edge falling? OLS of standardized daily returns on time with Newey-West errors. The test has limited
  power, so the smallest fall it could detect is reported too: no detection is not proof of no decline.
"""
import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from backend.app.core.metrics import _moments, stationary_bootstrap_counts
from backend.app.core.timeseries import cusum_break, optimal_block, sharpe_annualised

TRADING_DAYS = 252
MIN_TREND_DAYS = 252
MIN_YEAR_DAYS = 60


def daily_returns(equity: np.ndarray, trade_day: np.ndarray, start: float) -> np.ndarray:
    """Return of each trade day on the equity it started with (0 once the account is gone)."""
    last = np.flatnonzero(np.append(np.diff(trade_day) != 0, True))
    closes = np.concatenate(([start], equity[last]))
    prev = closes[:-1]
    return np.divide(np.diff(closes), prev, out=np.zeros(len(prev)), where=prev > 0)


def days_per_year(trade_days) -> float:
    """Observed trade days per calendar year from yyyymmdd values (~252 futures, ~365 crypto)."""
    d = np.unique(np.asarray(trade_days, dtype=np.int64))
    if len(d) < 2 or d[0] < 19000101:  # not yyyymmdd (synthetic day numbers): keep the futures convention
        return float(TRADING_DAYS)
    t = pd.to_datetime(d.astype(str), format="%Y%m%d", errors="coerce")
    if t.isna().any():
        return float(TRADING_DAYS)
    span = (t[-1] - t[0]).days
    return (len(d) - 1) * 365.25 / span if span > 0 else float(TRADING_DAYS)


def _sharpe(r: np.ndarray, dpy: float = TRADING_DAYS) -> float:
    sd = r.std()
    return float(r.mean() / sd * math.sqrt(dpy)) if sd > 1e-12 else 0.0


def _interval(r: np.ndarray, reps: int, seed: int, dpy: float = TRADING_DAYS) -> Optional[list]:
    t = len(r)
    if t < 20 or r.std() <= 1e-12:
        return None
    counts = stationary_bootstrap_counts(t, reps, optimal_block(r), np.random.default_rng(seed))
    mean = counts @ r / t
    sd = np.sqrt(np.maximum(counts @ (r * r) / t - mean * mean, 0.0))
    sr = np.divide(mean, sd, out=np.zeros(reps), where=sd > 1e-12) * math.sqrt(dpy)
    return [round(float(np.percentile(sr, 2.5)), 3), round(float(np.percentile(sr, 97.5)), 3)]


def min_track_record(sr: float, skew: float, kurt: float, confidence: float = 0.95) -> Optional[float]:
    """Observations needed. sr is per observation, kurt raw (3 = Normal). None without a positive Sharpe."""
    if sr <= 0:
        return None
    return float(1.0 + (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr) * (norm.ppf(confidence) / sr) ** 2)


def haircut_sharpe(sr_annual: float, years: float, n_trials: float) -> Optional[float]:
    """Annual Sharpe after Bonferroni over n_trials. None without a positive Sharpe; 0 when nothing survives."""
    if sr_annual <= 0 or years <= 0:
        return None
    t = sr_annual * math.sqrt(years)
    log_p = math.log(2.0) + norm.logsf(t) + math.log(max(1.0, n_trials))  # in logs: extreme t would underflow
    if log_p >= 0:
        return 0.0
    return float(max(-norm.ppf(math.exp(log_p) / 2.0), 0.0) / math.sqrt(years)) if log_p > -700 else sr_annual


def edge_factor(conf: Dict[str, Any]) -> float:
    """Share of the average profit that survives the haircut. No positive edge: nothing to take off."""
    h = conf.get("haircut_sharpe")
    if h is None or conf["sharpe"] <= 0:
        return 1.0
    return min(1.0, max(0.0, h / conf["sharpe"]))


def edge_trend(r: np.ndarray, trade_days: np.ndarray, confidence_reps: int = 300, seed: int = 0) -> Optional[Dict[str, Any]]:
    """trade_days: yyyymmdd of each return. Slope = change of the annual Sharpe per year."""
    n = len(r)
    sd = r.std()
    if n < MIN_TREND_DAYS or sd <= 1e-12:
        return None
    dpy = days_per_year(trade_days)
    y = r / sd * math.sqrt(dpy)
    x = (np.arange(n) - (n - 1) / 2.0) / dpy
    slope = float(x @ y / (x @ x))
    u = (y - y.mean() - slope * x) * x
    lags = int(4 * (n / 100.0) ** (2.0 / 9.0))
    s = u @ u
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k])
    se = math.sqrt(s) / float(x @ x)
    tstat = slope / se if se > 0 else 0.0
    rows = []
    years = np.asarray(trade_days) // 10000
    for year in np.unique(years):
        part = r[years == year]
        if len(part) >= MIN_YEAR_DAYS:
            rows.append({"year": int(year), "days": len(part), "sharpe": round(_sharpe(part, dpy), 3),
                         "ci95": _interval(part, confidence_reps, seed, dpy)})
    half = n // 2
    return {"slope_per_year": round(slope, 4), "t": round(tstat, 2), "declining": tstat < -1.96,
            "detectable_slope_per_year": round(1.96 * se, 4),
            "sharpe_first_half": round(_sharpe(r[:half], dpy), 3), "sharpe_second_half": round(_sharpe(r[half:], dpy), 3),
            "years": rows}


def confidence_report(r: np.ndarray, trade_days: np.ndarray, n_trials: float = 1.0, total_trials: int = 0,
                      reps: int = 1000, seed: int = 0) -> Optional[Dict[str, Any]]:
    """r: daily returns. n_trials: effective independent trials so far, total_trials: raw count."""
    n = len(r)
    if n < 3:
        return None
    dpy = days_per_year(trade_days)
    years = n / dpy
    sr = _sharpe(r, dpy)
    per_day = sr / math.sqrt(dpy)
    skew, kurt = _moments(r)
    trl = min_track_record(per_day, skew, kurt)
    n_trials = max(1.0, float(n_trials))
    hc = haircut_sharpe(sr, years, n_trials)
    lo = sharpe_annualised(r, dpy)
    return {"days": n, "years": round(years, 2), "sharpe": round(sr, 3),
            # Lo (2002): annual Sharpe with the days' autocorrelation; sqrt(days) assumes independent days
            "sharpe_lo": round(lo["sharpe_lo"], 3), "eta": round(lo["eta"], 3), "acf": lo["rho"][:5],
            "block": round(optimal_block(r), 2), "edge_break": cusum_break(r), "sharpe_ci95": _interval(r, reps, seed, dpy), "days_per_year": round(dpy, 1),
            "skew": round(skew, 3), "kurtosis": round(kurt, 3),
            "min_track_record_years": None if trl is None else round(trl / dpy, 2),
            "enough_data": None if trl is None else trl / dpy <= years,
            "n_trials": round(n_trials, 1), "total_trials": int(total_trials),
            "haircut_sharpe": None if hc is None else round(hc, 3), "trend": edge_trend(r, trade_days, seed=seed)}
