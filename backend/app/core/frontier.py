"""Mean-variance frontier (Markowitz 1952; closed form Merton 1972) and its benchmarks.

Classic constants (Merton 1972 lettering): with S = Sigma^-1,
    A = 1'S mu,  B = mu'S mu,  C = 1'S 1,  D = B C - A^2.
Fully invested, shorts allowed:
    sigma^2(mu_p) = (C mu_p^2 - 2 A mu_p + B) / D,         frontier variance
    w(mu_p) = [ (B - A mu_p) S 1 + (C mu_p - A) S mu ] / D,  frontier weights
    GMV: w = S 1 / C, mu = A / C, sigma^2 = 1 / C.
With a risk-free rate rf (Tobin 1958; Sharpe 1964):
    tangency w = S (mu - rf 1) / (A - rf C),  SR_tan^2 = B - 2 rf A + rf^2 C.
Long-only (w >= 0): no closed form; solved as a QP (SLSQP). Long-only max Sharpe uses the Schaible / Cornuejols-
Tutuncu transform: min y'Sigma y s.t. (mu - rf)'y = 1, y >= 0, w = y / 1'y (Palomar 2025, ch. 7).
Benchmarks every optimiser must beat out of sample (DeMiguel, Garlappi, Uppal 2009): 1/N, inverse volatility,
equal risk contribution (Maillard, Roncalli, Teiletche 2010).
Inputs are per-period arithmetic (excess) returns on notional; mu and Sigma must use the same frequency.
"""
from typing import Any, Dict

import numpy as np
from scipy.optimize import minimize

from backend.app.core.portfolio import _risk_parity


def constants(mu, cov) -> Dict[str, float]:
    mu = np.asarray(mu, float); one = np.ones(len(mu))
    S1 = np.linalg.solve(cov, one); Sm = np.linalg.solve(cov, mu)
    A, B, C = float(one @ Sm), float(mu @ Sm), float(one @ S1)
    return {"A": A, "B": B, "C": C, "D": B * C - A * A, "cond": float(np.linalg.cond(cov))}


def frontier_point(mu, cov, target: float) -> Dict[str, Any]:
    mu = np.asarray(mu, float); k = constants(mu, cov)
    S1 = np.linalg.solve(cov, np.ones(len(mu))); Sm = np.linalg.solve(cov, mu)
    w = ((k["B"] - k["A"] * target) * S1 + (k["C"] * target - k["A"]) * Sm) / k["D"]
    var = (k["C"] * target ** 2 - 2 * k["A"] * target + k["B"]) / k["D"]
    return {"w": w, "mu": target, "sigma": float(np.sqrt(var))}


def gmv(cov) -> np.ndarray:
    s = np.linalg.solve(cov, np.ones(len(cov)))
    return s / s.sum()


def tangency(mu, cov, rf: float = 0.0) -> np.ndarray:
    s = np.linalg.solve(cov, np.asarray(mu, float) - rf)
    return s / s.sum()


def _stats(w, mu, cov, rf=0.0):
    m = float(w @ mu); s = float(np.sqrt(w @ cov @ w))
    return {"w": [float(x) for x in w], "mu": m, "sigma": s, "sharpe": (m - rf) / s if s > 0 else None}


def long_only_min_var(mu, cov, target=None) -> np.ndarray:
    n = len(cov); mu = np.asarray(mu, float)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if target is not None:
        cons.append({"type": "ineq", "fun": lambda w: w @ mu - target})
    r = minimize(lambda w: w @ cov @ w, np.ones(n) / n, jac=lambda w: 2 * cov @ w, method="SLSQP",
                 bounds=[(0, 1)] * n, constraints=cons, options={"ftol": 1e-15, "maxiter": 1000})
    return np.clip(r.x, 0, None) / np.clip(r.x, 0, None).sum()


def long_only_max_sharpe(mu, cov, rf: float = 0.0):
    ex = np.asarray(mu, float) - rf
    if ex.max() <= 0:
        return None                     # no portfolio beats cash
    n = len(cov)
    y0 = np.where(ex > 0, 1.0, 0.0); y0 /= y0 @ ex
    r = minimize(lambda y: y @ cov @ y, y0, jac=lambda y: 2 * cov @ y, method="SLSQP", bounds=[(0, None)] * n,
                 constraints=[{"type": "eq", "fun": lambda y: y @ ex - 1}], options={"ftol": 1e-15, "maxiter": 1000})
    y = np.clip(r.x, 0, None)
    return y / y.sum()


def analyse(mu, cov, rf: float = 0.0, names=None, points: int = 40) -> Dict[str, Any]:
    mu = np.asarray(mu, float); cov = np.asarray(cov, float); n = len(mu)
    k = constants(mu, cov)
    g = gmv(cov); vols = np.sqrt(np.diag(cov))
    lo = float(g @ mu); hi = float(mu.max())
    targets = np.linspace(lo, hi + (hi - lo) * 0.5, points)
    lmin = np.linspace(float(long_only_min_var(mu, cov) @ mu), hi, points)
    out = {
        "names": names or [f"a{i}" for i in range(n)], "constants": k,
        "frontier": [{"mu": t, "sigma": frontier_point(mu, cov, t)["sigma"]} for t in targets],
        "frontier_long_only": [_stats(long_only_min_var(mu, cov, t), mu, cov, rf) for t in lmin],
        "portfolios": {
            "gmv": _stats(g, mu, cov, rf),
            "gmv_long_only": _stats(long_only_min_var(mu, cov), mu, cov, rf),
            "equal_weight": _stats(np.ones(n) / n, mu, cov, rf),
            "inverse_vol": _stats((1 / vols) / (1 / vols).sum(), mu, cov, rf),
            "risk_parity": _stats(_risk_parity(cov), mu, cov, rf),
        },
        "assets": [{"mu": float(mu[i]), "sigma": float(vols[i])} for i in range(n)],
    }
    if (k["A"] - rf * k["C"]) > 0:
        out["portfolios"]["tangency"] = _stats(tangency(mu, cov, rf), mu, cov, rf)
    mo = long_only_max_sharpe(mu, cov, rf)
    if mo is not None:
        out["portfolios"]["max_sharpe_long_only"] = _stats(mo, mu, cov, rf)
    return out
