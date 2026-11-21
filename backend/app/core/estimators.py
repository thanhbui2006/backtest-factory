"""Market-character estimators, in POINTS (the price files are additively back-adjusted: point differences are exact,
ratios and logs are not). For an arithmetic Brownian motion every formula below is the exact analogue of the
log-price original, so nothing is approximated by working in points.

Range variance per bar (O, H, L, C of one bar; prev close C_{-1}):
  Parkinson (1980, J. Business 53):        (H - L)^2 / (4 ln 2)
  Garman-Klass (1980, J. Business 53):     0.5 (H - L)^2 - (2 ln 2 - 1) (C - O)^2
  Rogers-Satchell (1991, Ann. Appl. Prob.): (H - C)(H - O) + (L - C)(L - O)     (unbiased with drift)
  Yang-Zhang (2000, J. Business 73), window n: s_o^2 + k s_c^2 + (1 - k) mean(RS),
      s_o^2 = sample var of overnight O_t - C_{t-1}, s_c^2 = sample var of open-to-close C_t - O_t,
      k = 0.34 / (1.34 + (n + 1) / (n - 1)).
Variance ratio (Lo & MacKinlay 1988, RFS 1): overlapping q-bar sums of changes d_t, N changes, mu = mean(d):
  s_a^2 = sum (d - mu)^2 / (N - 1);  s_c^2 = sum_t (sum_{k<q} d_{t-k} - q mu)^2 / (q m),  m = (N - q + 1)(1 - q / N)
  VR(q) = s_c^2 / s_a^2.  Heteroskedasticity-robust z*(q) = sqrt(N) (VR - 1) / sqrt(theta),
  theta = sum_{j=1}^{q-1} [2 (q - j) / q]^2 delta_j,  delta_j = N sum_{t>j} e_t^2 e_{t-j}^2 / (sum e_t^2)^2, e = d - mu.
  VR > 1: positive autocorrelation (trend) at horizon q; VR < 1: mean reversion.
Drawdown:
  Expected maximum drawdown of a driftless Brownian motion over horizon T (Magdon-Ismail et al. 2004,
  J. Appl. Prob. 41): sqrt(pi / 2) sigma sqrt(T).
  Betting a fraction c of the Kelly fraction on a GBM, P(wealth ever falls to x W0) = x^(2/c - 1)
  (from the hitting probability of a drifting Brownian motion: drift (c - c^2/2) S^2, volatility c S)."""
import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

LN2 = math.log(2.0)


def parkinson(h, l):
    return (np.asarray(h) - np.asarray(l)) ** 2 / (4 * LN2)


def garman_klass(o, h, l, c):
    o, h, l, c = map(np.asarray, (o, h, l, c))
    return 0.5 * (h - l) ** 2 - (2 * LN2 - 1) * (c - o) ** 2


def rogers_satchell(o, h, l, c):
    o, h, l, c = map(np.asarray, (o, h, l, c))
    return (h - c) * (h - o) + (l - c) * (l - o)


def yang_zhang(df: pd.DataFrame, n: int = 21) -> pd.Series:
    """Rolling per-bar variance over the last n bars (uses only bars <= t)."""
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    on = df["open"] - df["close"].shift(1)
    oc = df["close"] - df["open"]
    rs = pd.Series(rogers_satchell(df["open"], df["high"], df["low"], df["close"]), index=df.index)
    return on.rolling(n).var() + k * oc.rolling(n).var() + (1 - k) * rs.rolling(n).mean()


def variance_ratio(d, q: int) -> Optional[Dict[str, float]]:
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if q < 2 or n < 4 * q:
        return None
    mu = d.mean()
    e = d - mu
    sa = (e ** 2).sum() / (n - 1)
    csum = np.convolve(d, np.ones(q), mode="valid")                 # overlapping q-bar sums, N - q + 1 of them
    m = (n - q + 1) * (1 - q / n)
    sc = ((csum - q * mu) ** 2).sum() / (q * m)
    vr = sc / sa
    e2 = e ** 2
    den = e2.sum() ** 2
    theta = sum((2 * (q - j) / q) ** 2 * n * (e2[j:] * e2[:-j]).sum() / den for j in range(1, q))
    z = math.sqrt(n) * (vr - 1) / math.sqrt(theta) if theta > 0 else float("nan")
    from scipy.stats import norm
    return {"q": q, "vr": float(vr), "z": float(z), "p": float(2 * norm.sf(abs(z)))}


def expected_mdd_driftless(sigma: float, t: float) -> float:
    return math.sqrt(math.pi / 2) * sigma * math.sqrt(t)


def kelly_drawdown_prob(x: float, c: float) -> float:
    """P(wealth ever touches x * W0), 0 < x < 1, betting c x Kelly (c > 0). c >= 2 makes ruin-level losses certain."""
    return 1.0 if c >= 2 else float(x ** (2.0 / c - 1.0))


def character(df: pd.DataFrame, qs=(2, 5, 10, 21, 63)) -> Dict[str, Any]:
    """Per-instrument summary for the Dev lab: variance ratios at several horizons on daily point changes, and the
    efficiency of each range estimator vs close-to-close (ratio of the estimators' sampling variances of the mean
    variance, measured on this data)."""
    d = df["close"].diff().dropna().to_numpy()
    vrs = [v for v in (variance_ratio(d, q) for q in qs) if v]
    cc = df["close"].diff() ** 2
    est = {"Parkinson": parkinson(df["high"], df["low"]),
           "Garman-Klass": garman_klass(df["open"], df["high"], df["low"], df["close"]),
           "Rogers-Satchell": rogers_satchell(df["open"], df["high"], df["low"], df["close"])}
    # efficiency of a 21-bar mean of each estimator as a predictor of next-21-bar realized close-to-close variance
    fut = cc[::-1].rolling(21).mean()[::-1].shift(-1)
    rows = []
    for name, v in [("Close-to-close", cc)] + list(est.items()):
        s = pd.Series(np.asarray(v, dtype=float), index=df.index).rolling(21).mean()
        ok = s.notna() & fut.notna() & (s > 0) & (fut > 0)
        a, b = s[ok].to_numpy(), fut[ok].to_numpy()
        ql = float(np.mean(b / a - np.log(b / a) - 1)) if len(a) else None   # QLIKE loss (Patton 2011), lower = better
        rows.append({"name": name, "qlike": ql, "mean_var": float(np.nanmean(np.asarray(v, dtype=float)))})
    return {"variance_ratio": vrs, "range_vol": rows}
