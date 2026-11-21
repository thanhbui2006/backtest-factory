"""Development Lab models, each written from the equations of its original paper (text checked, not from memory).

TSMOM - Moskowitz, Ooi, Pedersen (2012), "Time series momentum", JFE 104, 228-250.
  Sec. 2.4 eq. (1): s_t^2 = 261 * sum_i (1-d) d^i (r_{t-1-i} - rbar_t)^2, d/(1-d) = 60 days (centre of mass),
  rbar_t the exponentially weighted average return computed the same way; s at t uses returns up to t-1 only.
  Sec. 4: position = sign(past 12-month excess return) * 40% / s, rebalanced monthly.
  Published Sharpe (> 1) is gross, on a 58-instrument diversified portfolio; one contract alone earns far less.
HAR-RV - Corsi (2009), "A simple approximate long-memory model of realized volatility", JFEc 7(2), 174-196.
  Eq. (3): RV_t^(d) = sqrt(sum_j r_{t,j}^2), intraday log returns (volatility, not variance).
  Eq. (4): RV^(w) = mean of the last 5 daily RVs, RV^(m) = mean of the last 22.
  RV_{t+1}^(d) = c + b_d RV_t^(d) + b_w RV_t^(w) + b_m RV_t^(m) + e, fitted by OLS.
"""
from typing import Any, Dict

import numpy as np
import pandas as pd

MOP_DELTA = 60.0 / 61.0     # d / (1 - d) = 60
MOP_ANNUAL = 261


def mop_ex_ante_vol(daily_returns: pd.Series) -> pd.Series:
    """Annualised ex ante volatility s_t (MOP eq. 1); the value at t uses returns r_0 .. r_{t-1}."""
    r = pd.Series(daily_returns, dtype=float)
    ew = dict(alpha=1 - MOP_DELTA, adjust=True)     # normalised weights (1-d)d^i / sum, exact on a finite history
    m1 = r.ewm(**ew).mean()
    m2 = (r ** 2).ewm(**ew).mean()
    var = (m2 - m1 ** 2).clip(lower=0) * MOP_ANNUAL
    return np.sqrt(var).shift(1)


def tsmom(close: pd.Series, lookback_days: int = 252, target_vol: float = 0.40) -> pd.DataFrame:
    """Single-instrument TSMOM on daily closes. At each month's last bar t: signal = sign(close_t / close_{t-L} - 1),
    weight = signal * target_vol / s, with s the MOP volatility using returns through t. The weight is held over the
    next month; pnl_t = weight_{t-1} * r_t (a return on notional, before costs)."""
    p = pd.Series(close, dtype=float)
    r = p.pct_change()
    sigma_through_t = mop_ex_ante_vol(r).shift(-1)                  # value at t includes r_t
    month_end = p.index.to_series().groupby(p.index.to_period("M")).transform("max") == p.index.to_series()
    past = p / p.shift(lookback_days) - 1
    decide = month_end & past.notna() & sigma_through_t.gt(0)
    signal = np.sign(past).where(decide)
    sigma = sigma_through_t.where(decide)
    weight = (signal * target_vol / sigma)
    out = pd.DataFrame({"signal": signal.ffill(), "sigma": sigma.ffill(), "weight": weight.ffill()})
    out["ret"] = r
    out["pnl"] = out["weight"].shift(1) * r
    return out


def realized_vol(intraday_close: pd.Series, day=None) -> pd.Series:
    """Daily RV (Corsi eq. 3): sqrt of the sum of squared intraday log returns; the overnight gap is excluded.
    day: the session label of each bar (a CME session spans midnight); default the calendar date of the index."""
    c = pd.Series(intraday_close, dtype=float)
    day = c.index.normalize() if day is None else np.asarray(day)
    lr = np.log(c).groupby(day).diff()
    return np.sqrt((lr ** 2).groupby(day).sum()).rename("rv")


def har_fit(rv: pd.Series) -> Dict[str, Any]:
    """OLS fit of the HAR-RV regression and the one-day-ahead forecast from the last observation."""
    rv = pd.Series(rv, dtype=float).reset_index(drop=True)
    X = pd.DataFrame({"d": rv, "w": rv.rolling(5).mean(), "m": rv.rolling(22).mean()})
    y = rv.shift(-1)
    ok = X.notna().all(axis=1) & y.notna()
    A = np.column_stack([np.ones(ok.sum()), X[ok].to_numpy()])
    coef, *_ = np.linalg.lstsq(A, y[ok].to_numpy(), rcond=None)
    resid = y[ok].to_numpy() - A @ coef
    r2 = 1 - resid.var() / y[ok].var(ddof=0)
    last = X.iloc[-1]
    fc = float(coef[0] + coef[1] * last["d"] + coef[2] * last["w"] + coef[3] * last["m"])
    return {"c": float(coef[0]), "beta_d": float(coef[1]), "beta_w": float(coef[2]), "beta_m": float(coef[3]),
            "r2": float(r2), "n": int(ok.sum()), "forecast": fc}


def tsmom_futures(close: pd.Series, point_value: float, capital: float, lookback_days: int = 252,
                  target_vol: float = 0.40) -> pd.DataFrame:
    """TSMOM on an additively back-adjusted continuous future, where only price differences are exact (a % return
    on adjusted prices is not). Same rule as MOP, in dollars: signal = sign(close_t - close_{t-L}); the MOP
    volatility estimator runs on daily point changes; contracts = target_vol * capital / (s_points * point_value),
    so the position's expected annual volatility is target_vol of capital. pnl_t = contracts_{t-1} * dP_t * PV."""
    p = pd.Series(close, dtype=float)
    dp = p.diff()
    sigma_through_t = mop_ex_ante_vol(dp).shift(-1)
    month_end = p.index.to_series().groupby(p.index.to_period("M")).transform("max") == p.index.to_series()
    past = p - p.shift(lookback_days)
    decide = month_end & past.notna() & sigma_through_t.gt(0)
    signal = np.sign(past).where(decide)
    sigma = sigma_through_t.where(decide)
    contracts = signal * target_vol * capital / (sigma * point_value)
    out = pd.DataFrame({"signal": signal.ffill(), "sigma_points": sigma.ffill(), "contracts": contracts.ffill()})
    out["dp"] = dp
    out["pnl"] = out["contracts"].shift(1) * dp * point_value
    return out


def min_variance_hedge(spot: np.ndarray, fut: np.ndarray) -> Dict[str, float]:
    """Johnson (1960) / Ederington (1979). Hedged position H = dS - h dF. Var(H) is minimised at
    h* = Cov(dS, dF) / Var(dF) (the OLS slope of dS on dF). Hedging effectiveness HE = 1 - Var(H)/Var(dS),
    which at h* equals rho^2 (the regression R^2). Inputs are matched price changes (or returns)."""
    s, f = np.asarray(spot, float), np.asarray(fut, float)
    ok = np.isfinite(s) & np.isfinite(f)
    s, f = s[ok], f[ok]
    cov = np.cov(s, f, ddof=1)
    h = cov[0, 1] / cov[1, 1]
    he = 1 - np.var(s - h * f, ddof=1) / cov[0, 0]
    rho = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    return {"h": float(h), "he": float(he), "rho": float(rho), "n": int(len(s))}


def _rg_filter(theta, r, lx, lh0):
    w, b, g, xi, phi, t1, t2, lsu = theta
    n = len(r)
    lh = np.empty(n)
    lh[0] = lh0
    for t in range(1, n):
        lh[t] = w + b * lh[t - 1] + g * lx[t - 1]
    return lh


def fit_realized_garch(r, x) -> Dict[str, Any]:
    """Log-linear Realized GARCH(1,1), Hansen, Huang & Shek (2012, JAE; CREATES RP 2010-13) eqs. (4)-(5):
        r_t = sqrt(h_t) z_t,
        log h_t = omega + beta log h_{t-1} + gamma log x_{t-1},
        log x_t = xi + phi log h_t + tau(z_t) + u_t,  tau(z) = tau1 z + tau2 (z^2 - 1),  u_t ~ (0, sigma_u^2).
    x_t is a realized VARIANCE measure (the paper uses the realized kernel), r_t a demeaned return in the same units.
    Gaussian quasi log-likelihood (sec. 4): l = -1/2 sum[log 2pi + log h + r^2/h] - 1/2 sum[log 2pi + log s_u^2 + u^2/s_u^2].
    log h_0 = log of the sample variance of r. Persistence pi = beta + phi gamma."""
    from scipy.optimize import minimize
    r = np.asarray(r, float); x = np.asarray(x, float)
    ok = np.isfinite(r) & np.isfinite(x) & (x > 0)
    r, x = r[ok], x[ok]
    if len(r) < 250:
        raise ValueError("Realized GARCH needs at least 250 days")
    scale = r.std()
    r_s = r / scale
    lx = np.log(x / scale ** 2)
    lh0 = float(np.log(r_s.var()))
    L2P = np.log(2 * np.pi)

    def parts(theta):
        lh = _rg_filter(theta, r_s, lx, lh0)
        h = np.exp(lh)
        z = r_s / np.sqrt(h)
        u = lx - (theta[3] + theta[4] * lh + theta[5] * z + theta[6] * (z * z - 1))
        su2 = np.exp(2 * theta[7])
        lr = -0.5 * np.sum(L2P + lh + r_s ** 2 / h)
        lxr = -0.5 * np.sum(L2P + np.log(su2) + u ** 2 / su2)
        return lr, lxr, lh, z

    def nll(theta):
        if abs(theta[1] + theta[4] * theta[2]) >= 0.9999:
            return 1e300
        lr, lxr, lh, _ = parts(theta)
        v = -(lr + lxr)
        return v if np.isfinite(v) else 1e300

    start = np.array([0.05, 0.6, 0.35, -0.2, 1.0, -0.05, 0.05, np.log(0.4)])
    res = minimize(nll, start, method="Nelder-Mead", options={"maxiter": 40000, "maxfev": 40000, "xatol": 1e-8, "fatol": 1e-9})
    res = minimize(nll, res.x, method="BFGS")
    th = res.x
    lr, lxr, lh, z = parts(th)
    w, b, g, xi, phi, t1, t2, lsu = th
    # back to original units: log h = log h_s + 2 log scale, log x likewise
    c = 2 * np.log(scale)
    omega = w + c * (1 - b - g)
    xi_o = xi + c * (1 - phi)
    lh_next = w + b * lh[-1] + g * lx[-1]
    n = len(r)
    return {"omega": float(omega), "beta": float(b), "gamma": float(g), "xi": float(xi_o), "phi": float(phi),
            "tau1": float(t1), "tau2": float(t2), "sigma_u": float(np.exp(lsu)), "persistence": float(b + phi * g),
            "loglik_r": float(lr - n * np.log(scale)), "loglik_x_given_r": float(lxr),
            "loglik": float(lr - n * np.log(scale) + lxr), "n": int(n), "converged": bool(res.status in (0, 2)),  # 2 = BFGS precision loss at a flat optimum
            "forecast_h": float(np.exp(lh_next + c))}
