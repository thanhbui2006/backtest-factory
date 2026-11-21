"""Time-series corrections used across the app.

- optimal_block: stationary-bootstrap mean block length by Politis & White (2004), with the correction of Patton,
  Politis & White (2009) (the stationary-bootstrap constant is unchanged by it). Replaces the fixed n^(1/3) rule,
  which ignores how dependent the series actually is.
- lo_eta / sharpe_annualised: Lo (2002), "The statistics of Sharpe ratios": with autocorrelated returns the q-period
  Sharpe is eta(q) x the one-period Sharpe, eta(q) = q / sqrt(q + 2 sum_{k=1}^{q-1} (q - k) rho_k). sqrt(q) is the
  special case rho = 0 and overstates the annual Sharpe when days are positively autocorrelated.
- cusum_break: OLS-CUSUM test of a constant mean (Ploberger & Kramer 1992): max_t |sum_{i<=t} (x_i - mean)| /
  (sigma_LR sqrt(T)) has the Kolmogorov (sup |Brownian bridge|) distribution under no break; 1.358 at 5%. sigma_LR is
  the Newey-West long-run deviation, so autocorrelated days do not fake a break. The argmax is the break estimate.
- min_backtest_years: Minimum backtest length (Bailey, Borwein, Lopez de Prado & Zhu 2014): with N independent
  no-skill configurations, the expected best in-sample annual Sharpe after Y years is E[max_N] / sqrt(Y); the data must
  be longer than (E[max_N] / SR)^2 years before an annual Sharpe of SR can stand out from that luck.
"""
import math
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.stats import kstwobign


def _acf(x: np.ndarray, kmax: int) -> np.ndarray:
    x = x - x.mean()
    d = float(x @ x)
    if d <= 0:
        return np.zeros(kmax + 1)
    return np.array([1.0] + [float(x[k:] @ x[:-k]) / d for k in range(1, kmax + 1)])


def optimal_block(x: Sequence[float], cap: Optional[float] = None) -> float:
    """Politis-White automatic mean block length for the stationary bootstrap (>= 1)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 10 or x.std() == 0:
        return 1.0
    kn = max(5, int(math.ceil(math.sqrt(math.log10(n)))))
    m_max = int(math.ceil(math.sqrt(n))) + kn
    rho = _acf(x, min(m_max + kn, n - 1))
    thr = 2.0 * math.sqrt(math.log10(n) / n)  # c = 2
    # smallest m after which kn consecutive autocorrelations are insignificant
    m_hat = m_max
    for m in range(0, m_max + 1):  # m = 0: no significant lag at all, block 1
        if np.all(np.abs(rho[m + 1:m + 1 + kn]) < thr):
            m_hat = m
            break
    big_m = min(2 * m_hat, m_max)
    if big_m == 0:
        return 1.0
    k = np.arange(-big_m, big_m + 1)
    t = np.abs(k) / big_m if big_m > 0 else np.zeros(1)
    lam = np.where(t <= 0.5, 1.0, np.where(t <= 1.0, 2.0 * (1.0 - t), 0.0))  # flat-top kernel
    xc = x - x.mean()
    acov = np.array([float(xc[abs(j):] @ xc[:n - abs(j)]) / n for j in k])
    g = float(np.sum(lam * np.abs(k) * acov))
    d = 2.0 * float(np.sum(lam * acov)) ** 2
    if d <= 0:
        return 1.0
    b = (2.0 * g * g / d) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    b = max(1.0, b)
    return float(min(b, cap if cap else n / 3.0))


def lo_eta(q: int, rho: Sequence[float]) -> float:
    """eta(q) for rho_1..rho_{q-1}."""
    r = np.asarray(rho, dtype=float)[: q - 1]
    k = np.arange(1, len(r) + 1)
    denom = q + 2.0 * float(np.sum((q - k) * r))
    return q / math.sqrt(denom) if denom > 0 else math.sqrt(q)


def sharpe_annualised(x: Sequence[float], q: float = 252.0, max_lag: int = 10) -> Dict[str, Any]:
    """Per-period Sharpe scaled to q periods both ways. Autocorrelations past max_lag, and each lag inside it whose
    |rho| is below 2/sqrt(T), are set to 0: estimating 251 lags from a few years of days is noise."""
    x = np.asarray(x, dtype=float)
    sd = x.std()
    sr = float(x.mean() / sd) if sd > 0 else 0.0
    qi = int(round(q))
    rho = _acf(x, min(max_lag, len(x) - 2))[1:] if len(x) > 3 else np.zeros(0)
    thr = 2.0 / math.sqrt(max(len(x), 1))
    sig = rho.copy()
    sig[np.abs(sig) < thr] = 0.0  # insignificant lags add noise, not information
    full = np.zeros(max(qi - 1, 0))
    full[: min(len(sig), len(full))] = sig[: len(full)]
    eta = lo_eta(qi, full)
    return {"sharpe_sqrt": sr * math.sqrt(q), "sharpe_lo": sr * eta, "eta": eta, "sqrt_q": math.sqrt(q),
            "rho": [round(float(v), 4) for v in rho]}


def long_run_sd(x: np.ndarray) -> float:
    """Newey-West (Bartlett) long-run standard deviation, lag 4 (T/100)^(2/9)."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    lags = int(4 * (n / 100.0) ** (2.0 / 9.0))
    s = float(x @ x) / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2.0 * (1.0 - k / (lags + 1)) * float(x[k:] @ x[:-k]) / n
    return math.sqrt(max(s, 0.0))


def cusum_break(x: Sequence[float]) -> Optional[Dict[str, Any]]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 30:
        return None
    s = long_run_sd(x)
    if s <= 0:
        return None
    path = np.cumsum(x - x.mean())
    j = int(np.argmax(np.abs(path)))
    stat = float(abs(path[j]) / (s * math.sqrt(n)))
    k = j + 1  # observations up to and including the break point
    return {"stat": round(stat, 4), "p_value": float(kstwobign.sf(stat)), "critical_5pct": 1.358,
            "break_index": k, "mean_before": float(x[:k].mean()),
            "mean_after": float(x[k:].mean()) if k < n else None, "n": n}


def min_backtest_years(n_trials: float, target_sharpe: float = 1.0) -> float:
    from backend.app.core.metrics import expected_max_normal
    if target_sharpe <= 0:
        return math.inf
    return float((expected_max_normal(max(1.0, n_trials)) / target_sharpe) ** 2)
