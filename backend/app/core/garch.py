"""GJR-GARCH(1,1) and filtered historical simulation.

Model (Glosten, Jagannathan & Runkle 1993):
    r_t = mu + e_t,   e_t = sigma_t z_t,
    sigma_t^2 = omega + (alpha + gamma 1[e_{t-1} < 0]) e_{t-1}^2 + beta sigma_{t-1}^2,
    omega > 0, alpha, gamma, beta >= 0, alpha + beta + gamma / 2 < 1 (covariance stationary with symmetric z).
Fitted by Gaussian quasi-maximum likelihood (Bollerslev & Wooldridge 1992): maximise
    -1/2 sum_t (log sigma_t^2 + e_t^2 / sigma_t^2), sigma_1^2 = sample variance,
which is consistent for the variance parameters even when z is not Normal.

Filtered historical simulation (Barone-Adesi, Giannopoulos & Vosper 1999): the standardised residuals
z_t = e_t / sigma_t are resampled with replacement (their empirical, fat-tailed distribution, not a Normal) and fed
through the fitted recursion, so the synthetic market has the real tails AND volatility clustering. A plain shuffle
keeps the tails but loses the clustering; GBM loses both.
"""
import math
from typing import Any, Dict

import numpy as np
from scipy.optimize import minimize

try:
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None


def _filter_py(e, omega, alpha, gamma, beta, s0):
    n = len(e)
    s2 = np.empty(n)
    s2[0] = s0
    for i in range(1, n):
        x = e[i - 1]
        s2[i] = omega + (alpha + (gamma if x < 0 else 0.0)) * x * x + beta * s2[i - 1]
    return s2


_filter = njit(cache=True)(_filter_py) if njit else _filter_py


def _negll(theta, r, s0):
    mu, omega, alpha, gamma, beta = theta
    e = r - mu
    s2 = _filter(e, omega, alpha, gamma, beta, s0)
    if not np.all(s2 > 0) or not np.all(np.isfinite(s2)):
        return 1e300
    return 0.5 * float(np.sum(np.log(s2) + e * e / s2))


def fit_gjr(r) -> Dict[str, Any]:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 100 or r.std() == 0:
        raise ValueError("GARCH needs at least 100 non-constant returns")
    scale = r.std()
    x = r / scale  # fit on unit-variance data: better conditioned; omega scales by scale^2 afterwards
    s0 = float(x.var())
    start = np.array([x.mean(), 0.05 * s0, 0.05, 0.05, 0.85])
    bounds = [(-1.0, 1.0), (1e-8, 10.0), (0.0, 1.0), (0.0, 1.0), (0.0, 0.9999)]
    cons = [{"type": "ineq", "fun": lambda th: 0.9999 - th[2] - th[4] - th[3] / 2.0}]
    res = minimize(_negll, start, args=(x, s0), method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-10})
    mu, omega, alpha, gamma, beta = res.x
    e = x - mu
    s2 = _filter(e, omega, alpha, gamma, beta, s0)
    z = e / np.sqrt(s2)
    pers = alpha + beta + gamma / 2.0
    return {"mu": float(mu * scale), "omega": float(omega * scale * scale), "alpha": float(alpha),
            "gamma": float(gamma), "beta": float(beta), "persistence": float(pers),
            "uncond_sd": float(math.sqrt(omega / (1 - pers)) * scale) if pers < 1 else None,
            "loglik": float(-res.fun - 0.5 * len(x) * math.log(2 * math.pi) - len(x) * math.log(scale)),
            "converged": bool(res.success), "n": int(len(r)),
            "z": z.tolist(), "last_e": float(e[-1] * scale), "last_s2": float(s2[-1] * scale * scale),
            "first_s2": float(s2[0] * scale * scale)}


def _sim_py(zs, mu, omega, a, g, b, s2):
    n = len(zs)
    out = np.empty(n)
    e = 0.0
    for i in range(n):
        if i:
            s2 = omega + (a + (g if e < 0 else 0.0)) * e * e + b * s2
        e = math.sqrt(s2) * zs[i]
        out[i] = mu + e
    return out


_sim = njit(cache=True)(_sim_py) if njit else _sim_py


def simulate_fhs(fit: Dict[str, Any], n: int, rng: np.random.Generator, start_s2: float = None) -> np.ndarray:
    """n returns from the fitted recursion with resampled standardised residuals."""
    z = np.asarray(fit["z"], dtype=float)
    zs = z[rng.integers(0, len(z), size=n)]
    return _sim(zs, fit["mu"], fit["omega"], fit["alpha"], fit["gamma"], fit["beta"],
                fit["first_s2"] if start_s2 is None else float(start_s2))
