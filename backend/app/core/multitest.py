"""Multiple testing and Sharpe comparison, written from the original papers.

Adjusted p-values (m tests, p_(1) <= ... <= p_(m) sorted):
- holm (Holm 1979, family-wise error):           p~_(i) = max_{j <= i} min(1, (m - j + 1) p_(j))
- bh   (Benjamini & Hochberg 1995, FDR):         p~_(i) = min_{j >= i} min(1, m p_(j) / j)
- by   (Benjamini & Yekutieli 2001, FDR under any dependence): bh with m replaced by m c(m), c(m) = sum_{k<=m} 1/k.
  Harvey, Liu & Zhu (2016) use Holm and BHY for strategy / factor discovery.

stepm: Romano & Wolf (2005), "Stepwise multiple testing as formalized data snooping", studentized version.
  d: T x K of (strategy - benchmark) per period. t_k = sqrt(T) dbar_k / s_k. With A = models not yet rejected,
  c = the (1 - alpha) quantile over bootstrap samples of max_{k in A} sqrt(T) (dbar*_k - dbar_k) / s*_k; reject every
  k in A with t_k > c; repeat on the smaller A until nothing new is rejected. Controls the family-wise error rate
  asymptotically and, unlike White's Reality Check / Hansen's SPA, says WHICH models beat the benchmark.
  Resampling: stationary bootstrap (Politis & Romano 1994), mean block by Politis & White.

ledoit_wolf: Ledoit & Wolf (2008), "Robust performance hypothesis testing with the Sharpe ratio".
  y_t = (r1_t, r2_t, r1_t^2, r2_t^2), v = E[y] = (a, b, c, d); Delta = f(v) = a / sqrt(c - a^2) - b / sqrt(d - b^2).
  grad f = (c / (c - a^2)^1.5, -d / (d - b^2)^1.5, -a / (2 (c - a^2)^1.5), b / (2 (d - b^2)^1.5)).
  se(Delta) = sqrt(grad' Psi grad / T), Psi the HAC long-run covariance of y with the paper's choice: quadratic-spectral
  kernel, VAR(1) prewhitening and Andrews' automatic bandwidth (hac_qs).
  Bootstrap: circular block bootstrap with block b, k = floor(T / b) blocks; in each resample
  Psi* = (1 / k) sum_j zeta_j zeta_j', zeta_j = b^(-1/2) sum_{t in block j} (y*_t - v*), and
  p = (1 + #{ |Delta* - Delta| / se* >= |Delta| / se }) / (M + 1).
"""
import math
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.stats import norm

from backend.app.core.metrics import stationary_bootstrap_counts
from backend.app.core.timeseries import optimal_block


# ---------------------------------------------------------------- adjusted p-values
def _order(p):
    p = np.asarray(p, dtype=float)
    return p, np.argsort(p, kind="stable")


def holm(p) -> list:
    p, o = _order(p)
    m = len(p)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out.tolist()


def _step_up(p, scale: float) -> list:
    p, o = _order(p)
    m = len(p)
    raw = scale * m * p[o] / np.arange(1, m + 1)
    adj = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    out = np.empty(m)
    out[o] = adj
    return out.tolist()


def bh(p) -> list:
    return _step_up(p, 1.0)


def by(p) -> list:
    m = len(np.asarray(p))
    return _step_up(p, float(np.sum(1.0 / np.arange(1, m + 1))) if m else 1.0)


# ---------------------------------------------------------------- StepM
def stepm(d: np.ndarray, alpha: float = 0.05, reps: int = 1000, block: Optional[float] = None,
          seed: int = 0) -> Optional[Dict[str, Any]]:
    d = np.asarray(d, dtype=float)
    if d.ndim != 2 or d.shape[0] < 10:
        return None
    t, k = d.shape
    sd = d.std(axis=0)
    live = np.flatnonzero(sd > 0)
    if not len(live):
        return None
    x = d[:, live]
    m = x.mean(axis=0)
    tstat = m / sd[live] * math.sqrt(t)
    if block is None:
        block = float(np.median([optimal_block(x[:, j]) for j in range(min(x.shape[1], 50))]))
    counts = stationary_bootstrap_counts(t, reps, max(1.0, block), np.random.default_rng(seed))
    bm = counts @ x / t
    bsd = np.sqrt(np.maximum(counts @ (x * x) / t - bm * bm, 1e-300))
    z = (bm - m) / bsd * math.sqrt(t)  # reps x K, centred at the sample means (the least favourable null)
    active = np.ones(len(live), bool)
    rejected = np.zeros(len(live), bool)
    steps, crits = 0, []
    while active.any():
        c = float(np.quantile(z[:, active].max(axis=1), 1.0 - alpha))
        new = active & (tstat > c)
        crits.append(round(c, 4))
        steps += 1
        if not new.any():
            break
        rejected |= new
        active &= ~new
    return {"rejected": [int(live[j]) for j in np.flatnonzero(rejected)], "steps": steps, "critical": crits,
            "t_stats": {int(live[j]): round(float(tstat[j]), 3) for j in range(len(live))},
            "alpha": alpha, "reps": reps, "block": round(block, 2), "models": k, "periods": t}


# ---------------------------------------------------------------- Ledoit-Wolf
def _lw_parts(y: np.ndarray):
    v = y.mean(axis=0)
    a, b, c, d = v
    va, vb = c - a * a, d - b * b
    if va <= 0 or vb <= 0:
        return None
    delta = a / math.sqrt(va) - b / math.sqrt(vb)
    grad = np.array([c / va ** 1.5, -d / vb ** 1.5, -a / (2 * va ** 1.5), b / (2 * vb ** 1.5)])
    return v, delta, grad


def qs_kernel(x: float) -> float:
    """Quadratic-spectral kernel (Andrews 1991): k(x) = 25 / (12 pi^2 x^2) [sin(6 pi x / 5) / (6 pi x / 5) - cos(6 pi x / 5)]."""
    if x == 0:
        return 1.0
    a = 6.0 * math.pi * x / 5.0
    return 25.0 / (12.0 * math.pi ** 2 * x * x) * (math.sin(a) / a - math.cos(a))


def hac_qs(u: np.ndarray, return_info: bool = False):
    """Long-run covariance of the rows of u (T x p, any mean) with VAR(1) prewhitening (Andrews & Monahan 1992) and the
    quadratic-spectral kernel with Andrews' (1991) automatic bandwidth.
    1. u centred; OLS VAR(1) u_t = A u_{t-1} + v_t. Singular values of A above 0.97 are cut to 0.97 (Andrews & Monahan),
       so (I - A) stays invertible.
    2. Psi_v = sum_{j=-(n-1)}^{n-1} k(j / S) Gamma_j of the residuals v, Gamma_j = (1/n) sum_t v_t v_{t-j}'.
    3. S = 1.3221 (alpha(2) n)^(1/5), alpha(2) = sum_a 4 rho_a^2 s_a^4 / (1 - rho_a)^8 / sum_a s_a^4 / (1 - rho_a)^4 from
       AR(1) fits (rho_a, s_a^2) to each column of v (equal weights).
    4. Recolour: Psi = (I - A)^-1 Psi_v (I - A)^-1'."""
    u = np.asarray(u, dtype=float)
    u = u - u.mean(axis=0)
    t, p = u.shape
    x, y = u[:-1], u[1:]
    a = np.linalg.lstsq(x, y, rcond=None)[0].T  # y_t = A y_{t-1}
    uu, sv, vt = np.linalg.svd(a)
    if sv.max() > 0.97:
        a = uu @ np.diag(np.minimum(sv, 0.97)) @ vt
    v = y - x @ a.T
    n = len(v)
    num = den = 0.0
    for j in range(p):
        c = v[:, j]
        d = float(c[:-1] @ c[:-1])
        rho = float(c[1:] @ c[:-1]) / d if d > 0 else 0.0
        rho = max(min(rho, 0.97), -0.97)
        s2 = float(np.mean((c[1:] - rho * c[:-1]) ** 2))
        num += 4 * rho * rho * s2 * s2 / (1 - rho) ** 8
        den += s2 * s2 / (1 - rho) ** 4
    alpha2 = num / den if den > 0 else 0.0
    bw = 1.3221 * (alpha2 * n) ** 0.2
    psi = v.T @ v / n
    if bw > 0:
        for j in range(1, n):
            w = qs_kernel(j / bw)
            if abs(w) < 1e-6 and j > 5 * bw:
                break  # the QS kernel decays like 1 / x^2: the rest adds nothing
            g = v[j:].T @ v[:-j] / n
            psi += w * (g + g.T)
    inv = np.linalg.inv(np.eye(p) - a)
    out = inv @ psi @ inv.T
    out = (out + out.T) / 2
    return (out, {"bandwidth": bw, "var1": a}) if return_info else out


def ledoit_wolf(r1: Sequence[float], r2: Sequence[float], reps: int = 1000, block: Optional[int] = None,
                seed: int = 0) -> Optional[Dict[str, Any]]:
    """H0: equal Sharpe ratios of two return series observed on the same periods."""
    r1, r2 = np.asarray(r1, dtype=float), np.asarray(r2, dtype=float)
    t = len(r1)
    if t < 30 or len(r2) != t:
        return None
    y = np.column_stack((r1, r2, r1 * r1, r2 * r2))
    parts = _lw_parts(y)
    if parts is None:
        return None
    v, delta, grad = parts
    psi, info = hac_qs(y, return_info=True)
    se = math.sqrt(max(float(grad @ psi @ grad) / t, 1e-300))
    b = int(block or max(1, round(optimal_block(r1 - r2))))
    if not 1 <= b <= t // 2:
        raise ValueError(f"Ledoit-Wolf: block length {b} must be between 1 and T/2 = {t // 2}")
    k = t // b
    rng = np.random.default_rng(seed)
    stat = abs(delta) / se
    exceed, used = 0, 0
    for _ in range(reps):
        starts = rng.integers(0, t, size=k)
        idx = ((starts[:, None] + np.arange(b)[None, :]) % t)  # circular blocks
        ys = y[idx.ravel()]
        p = _lw_parts(ys)
        if p is None:
            continue
        vs, ds, gs = p
        zeta = (ys - vs).reshape(k, b, 4).sum(axis=1) / math.sqrt(b)
        psi = zeta.T @ zeta / k
        ses = math.sqrt(max(float(gs @ psi @ gs) / (k * b), 1e-300))
        exceed += abs(ds - delta) / ses >= stat
        used += 1
    return {"sharpe_1": round(float(v[0] / math.sqrt(v[2] - v[0] ** 2)), 6),
            "sharpe_2": round(float(v[1] / math.sqrt(v[3] - v[1] ** 2)), 6),
            "delta": float(delta), "se_hac": se, "z": round(delta / se, 4),
            "p_hac": float(2 * norm.sf(abs(delta) / se)),
            "p_boot": (exceed + 1) / (used + 1), "reps": used, "block": b, "periods": t,
            "kernel": "quadratic-spectral, VAR(1) prewhitened", "bandwidth": round(float(info["bandwidth"]), 3)}
