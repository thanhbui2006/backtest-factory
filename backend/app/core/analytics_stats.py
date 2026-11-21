"""Statistical upgrades for the Analytics tab (see reports/Backtest tear sheet analytics spec.md).

References (formulas below follow these):
  Lo (2002) "The Statistics of Sharpe Ratios"; Mertens (2002) non-normal SR variance; Opdyke (2007).
  RiskMetrics (1996) EWMA, lambda = 0.94.  Kupiec (1995) POF test; Christoffersen (1998) independence test.
  Zangari (1996) / Favre & Galeano (2002) Cornish-Fisher VaR; Maillard (2012) CF validity (monotonicity).
  Blom (1958) plotting positions; Hill (1975) tail index.  Politis & Romano (1994) stationary bootstrap.
  Martin & McCann (1989) Ulcer index; Chekhlov, Uryasev & Zabarankin (2005) CDaR;
  Magdon-Ismail et al. (2004) expected max drawdown of Brownian motion.  Bacon (2008) capture ratios, IR, TE.
  Tharp SQN; Kelly (1956); Wald & Wolfowitz (1940) runs test.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy


def _f(x) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return float(f"{x:.7g}") if np.isfinite(x) else None


def _l(a) -> List[Optional[float]]:
    return [_f(v) for v in np.asarray(a, dtype=float)]


# ---------------------------------------------------------------- rolling Sharpe bands / EWMA vol
def sharpe_bands(r: pd.Series, w: int, ppy: int, z: float = 1.96) -> Dict[str, Any]:
    """Pointwise SR +- z*SE, Mertens (2002): Var(SR) = (1 + SR^2/2 - g3*SR + (g4-3)/4*SR^2) / T, g4 = raw kurtosis."""
    roll = r.rolling(w, min_periods=w)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = roll.mean() / roll.std()
        g3, g4 = roll.skew(), roll.kurt() + 3.0
        var = (1 + 0.5 * sr ** 2 - g3 * sr + (g4 - 3) / 4 * sr ** 2) / w
        se = np.sqrt(var.clip(lower=0)) * np.sqrt(ppy)
    a = sr * np.sqrt(ppy)
    return {"lo": _l(a - z * se), "hi": _l(a + z * se), "se_last": _f(se.dropna().iloc[-1]) if se.notna().any() else None}


def sr_se(r: np.ndarray) -> float:
    """Full-sample per-period SR standard error (Mertens 2002)."""
    sd = r.std(ddof=1)
    if not sd > 0:
        return float("nan")
    sr = r.mean() / sd
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    return float(np.sqrt(max(0.0, (1 + 0.5 * sr ** 2 - g3 * sr + (g4 - 3) / 4 * sr ** 2) / len(r))))


def ewma_vol(r: pd.Series, ppy: int, lam: float = 0.94) -> List[Optional[float]]:
    """RiskMetrics: s2_t = lam*s2_{t-1} + (1-lam)*r_t^2 (zero mean), annualised."""
    return _l(np.sqrt((r ** 2).ewm(alpha=1 - lam, adjust=False).mean() * ppy))


# ---------------------------------------------------------------- VaR forecasts + backtests
def kupiec(n: int, x: int, p: float) -> Dict[str, Any]:
    """POF likelihood ratio, chi2(1); plus exact two-sided binomial p (better for small n)."""
    pi = x / n if n else 0.0
    lr = -2 * (xlogy(n - x, 1 - p) + xlogy(x, p)) + 2 * (xlogy(n - x, 1 - pi) + xlogy(x, pi))
    return {"lr": _f(lr), "p": _f(stats.chi2.sf(lr, 1)), "p_exact": _f(stats.binomtest(x, n, p).pvalue) if n else None}


def christoffersen(hits: np.ndarray) -> Dict[str, Any]:
    """Independence LR, chi2(1), from the 2x2 transition counts of the hit sequence."""
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / max(1, n00 + n01 + n10 + n11)
    l0 = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    l1 = xlogy(n00, 1 - p0) + xlogy(n01, p0) + xlogy(n10, 1 - p1) + xlogy(n11, p1)
    lr = -2 * (l0 - l1)
    return {"lr": _f(lr), "p": _f(stats.chi2.sf(lr, 1)), "counts": [n00, n01, n10, n11]}


def var_backtest(r: pd.Series, w: int, p: float = 0.05) -> Dict[str, Any]:
    """VaR_t forecast from the w returns BEFORE day t (no look-ahead); hit when r_t < VaR_t."""
    fc = r.rolling(w, min_periods=w).quantile(p).shift(1)
    ok = fc.notna().to_numpy()
    hits = (r.to_numpy() < fc.to_numpy()) & ok
    n, x = int(ok.sum()), int(hits.sum())
    if n < 20:
        return {"n": n}
    ku, ch = kupiec(n, x, p), christoffersen(hits[ok])
    cc = (ku["lr"] or 0) + (ch["lr"] or 0)
    return {"n": n, "hits": x, "expected": _f(n * p), "rate": _f(x / n), "forecast": _l(fc),
            "hit_index": np.flatnonzero(hits).tolist(), "kupiec": ku, "independence": ch,
            "cc": {"lr": _f(cc), "p": _f(stats.chi2.sf(cc, 2))}}


def cornish_fisher_z(z, s: float, k: float):
    """Modified quantile; k = excess kurtosis."""
    return z + (z ** 2 - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s ** 2 / 36


def var_models(r: np.ndarray, p: float = 0.05) -> Dict[str, Any]:
    mu, sd = r.mean(), r.std(ddof=1)
    s, k = stats.skew(r), stats.kurtosis(r)
    z = stats.norm.ppf(p)
    grid = np.linspace(-4, 4, 161)
    cf_ok = bool(np.all(np.diff(cornish_fisher_z(grid, s, k)) > 0))  # Maillard (2012): CF needs a monotone map
    df, loc, scale = stats.t.fit(r)
    hist = np.quantile(r, p)
    return {
        "p": p,
        "historical": _f(hist), "cvar_historical": _f(r[r <= hist].mean()),
        "gaussian": _f(mu + z * sd), "cvar_gaussian": _f(mu - sd * stats.norm.pdf(z) / p),
        "cornish_fisher": _f(mu + cornish_fisher_z(z, s, k) * sd) if cf_ok else None, "cf_valid": cf_ok,
        "student_t": _f(stats.t.ppf(p, df, loc, scale)), "t_df": _f(df),
    }


def active(r: np.ndarray) -> np.ndarray:
    """Days flat (r == 0) are a probability atom that wrecks t-fits, QQ and Hill; use active days when they dominate."""
    a = r[r != 0]
    return a if len(a) >= 30 and (r == 0).mean() > 0.2 else r


# ---------------------------------------------------------------- distribution shape
def qq_points(r: np.ndarray, max_pts: int = 400) -> Dict[str, Any]:
    """Sample quantiles vs normal and fitted Student-t at Blom positions (i - 3/8)/(n + 1/4)."""
    x = np.sort(r)
    n = len(x)
    pp = (np.arange(1, n + 1) - 0.375) / (n + 0.25)
    df, loc, scale = stats.t.fit(r)
    keep = np.unique(np.r_[np.linspace(0, n - 1, min(n, max_pts)).astype(int), np.arange(min(20, n)), np.arange(max(0, n - 20), n)])
    return {"sample": _l(x[keep]), "normal": _l(r.mean() + r.std(ddof=1) * stats.norm.ppf(pp[keep])),
            "student_t": _l(stats.t.ppf(pp[keep], df, loc, scale)), "t_df": _f(df)}


def hill(r: np.ndarray, left: bool = True) -> Dict[str, Any]:
    """Hill (1975): alpha_k = 1 / (mean(ln X_(i), i<=k) - ln X_(k+1)) on losses; SE = alpha/sqrt(k)."""
    x = np.sort((-r if left else r)[(-r if left else r) > 0])[::-1]
    if len(x) < 30:
        return {"k": [], "alpha": []}
    ks = np.unique(np.linspace(10, max(11, len(x) // 4), 40).astype(int))
    lx = np.log(x)
    al = np.array([1.0 / (lx[:k].mean() - lx[k]) for k in ks])
    k0 = int(np.sqrt(len(x)))  # common rule of thumb; read the plot for a stable region
    a0 = 1.0 / (lx[:k0].mean() - lx[k0])
    return {"k": ks.tolist(), "alpha": _l(al), "k_star": k0, "alpha_star": _f(a0), "se_star": _f(a0 / np.sqrt(k0))}


def stationary_bootstrap_horizons(r: np.ndarray, horizons, reps: int = 300, seed: int = 0) -> Dict[int, List[Optional[float]]]:
    """Politis & Romano (1994) resamples of the daily series (mean block n^(1/3)); 95% CI of the mean h-day return."""
    rng = np.random.default_rng(seed)
    n = len(r)
    block = max(1.0, n ** (1 / 3))
    lr = np.log1p(r)
    out = {h: [] for h in horizons if n > h + 1}
    pos = np.arange(n)
    for lo in range(0, reps, 50):  # vectorised in chunks: reps x n index matrix, bounded memory
        m = min(50, reps - lo)
        new = rng.random((m, n)) < 1 / block
        new[:, 0] = True
        starts = rng.integers(n, size=(m, n))
        seg = np.maximum.accumulate(np.where(new, pos, 0), axis=1)  # start position of each draw's block
        idx = (np.take_along_axis(starts, seg, axis=1) + (pos - seg)) % n
        c = np.concatenate([np.zeros((m, 1)), np.cumsum(lr[idx], axis=1)], axis=1)
        for h in out:
            out[h].extend(np.expm1(c[:, h:] - c[:, :-h]).mean(axis=1))
    return {h: _l(np.quantile(v, [0.025, 0.975])) for h, v in out.items()}


# ---------------------------------------------------------------- drawdown
def drawdown_metrics(wealth: np.ndarray, ppy: int, sims: int = 1000, seed: int = 0) -> Dict[str, Any]:
    dd = wealth / np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:] - 1  # high-water mark starts at 1.0
    years = len(wealth) / ppy
    cagr = wealth[-1] ** (1 / years) - 1 if years > 0 else np.nan
    mdd = dd.min()
    ulcer = np.sqrt(np.mean((dd * 100) ** 2))
    tail = np.sort(dd)[: max(1, int(np.ceil(0.05 * len(dd))))]  # worst 5% of drawdown observations
    # Actual MDD vs Brownian paths with the same drift/vol/length (Magdon-Ismail et al. 2004), in log-wealth
    lr = np.diff(np.log(np.r_[1.0, wealth]))
    mu, sd, n = lr.mean(), lr.std(ddof=1), len(lr)
    rng = np.random.default_rng(seed)
    paths = np.cumsum(rng.normal(mu, sd, size=(sims, n)), axis=1)
    paths = np.concatenate([np.zeros((sims, 1)), paths], axis=1)
    sim_mdd = (paths - np.maximum.accumulate(paths, axis=1)).min(axis=1)  # log drawdown (<= 0)
    act = np.log1p(mdd)
    return {
        "cagr": _f(cagr), "max_dd": _f(mdd), "calmar": _f(cagr / abs(mdd)) if mdd < 0 else None,
        "ulcer_index": _f(ulcer), "martin": _f(cagr * 100 / ulcer) if ulcer > 0 else None,
        "cdar95": _f(tail.mean()),
        "expected_mdd": _f(np.expm1(sim_mdd.mean())), "mdd_p05": _f(np.expm1(np.quantile(sim_mdd, 0.05))),
        "mdd_p95": _f(np.expm1(np.quantile(sim_mdd, 0.95))),
        "mdd_percentile": _f((sim_mdd <= act).mean()),  # share of random paths with a deeper drawdown
        "expected_mdd_zero_drift": _f(np.expm1(-np.sqrt(np.pi / 2) * sd * np.sqrt(n))),  # E[MDD]=1.2533*s*sqrt(T)
    }


# ---------------------------------------------------------------- relative to benchmark
def relative_stats(r: pd.Series, b: pd.Series, ppy: int) -> Dict[str, Any]:
    a = r - b
    te = a.std(ddof=1) * np.sqrt(ppy)
    comp = lambda s: (1 + s).prod() - 1
    rm, bm = r.resample("ME").apply(comp), b.resample("ME").apply(comp)
    up, dn = bm > 0, bm < 0

    def beta(mask):
        x, y = b[mask], r[mask]
        return _f(np.cov(y, x)[0, 1] / x.var()) if mask.sum() > 5 and x.var() > 0 else None

    def capture(mask):  # arithmetic, Bacon (2008) / PerformanceAnalytics UpDownRatios
        return _f(rm[mask].mean() / bm[mask].mean()) if mask.sum() >= 3 else None

    uc, dc = capture(up), capture(dn)
    return {"tracking_error": _f(te), "information_ratio": _f(a.mean() * ppy / te) if te > 0 else None,
            "up_capture": uc, "down_capture": dc, "capture_spread": _f(uc - dc) if uc is not None and dc is not None else None,
            "up_months": int(up.sum()), "down_months": int(dn.sum()),
            "up_beta": beta(b > 0), "down_beta": beta(b < 0),
            "scatter": {"bench": _l(bm), "strategy": _l(rm)}}


# ---------------------------------------------------------------- trades
def runs_test(wins: np.ndarray) -> Dict[str, Any]:
    """Wald-Wolfowitz: z = (R - E[R]) / sqrt(Var R); z < 0 -> streaky, z > 0 -> alternating."""
    n1, n2 = int(wins.sum()), int((~wins).sum())
    n = n1 + n2
    if n1 < 2 or n2 < 2:
        return {"z": None, "p": None, "reliable": False}
    runs = 1 + int((wins[1:] != wins[:-1]).sum())
    mu = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n ** 2 * (n - 1))
    z = (runs - mu) / np.sqrt(var)
    return {"runs": runs, "expected": _f(mu), "z": _f(z), "p": _f(2 * stats.norm.sf(abs(z))), "reliable": n1 >= 10 and n2 >= 10}


def trade_stats_plus(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(trades) < 2:
        return {"n": len(trades)}
    t = sorted(trades, key=lambda x: x["exit_unix"])
    pnl = np.array([x["pnl"] for x in t], float)
    fee = np.array([x.get("commission", 0.0) for x in t], float)
    wins = pnl > 0
    sd = pnl.std(ddof=1)
    aw = pnl[wins].mean() if wins.any() else 0.0
    al = -pnl[~wins].mean() if (~wins).any() else 0.0
    wr = wins.mean()
    kelly = wr - (1 - wr) / (aw / al) if aw > 0 and al > 0 else None
    when = pd.to_datetime([x["entry_unix"] for x in t], unit="s", utc=True)
    hw = pd.DataFrame({"h": when.hour, "d": when.day_of_week, "p": pnl}).groupby(["d", "h"])["p"].agg(["sum", "count"])
    return {
        "n": len(t), "expectancy": _f(pnl.mean()), "expectancy_se": _f(sd / np.sqrt(len(t))),
        "t_stat": _f(pnl.mean() / sd * np.sqrt(len(t))) if sd > 0 else None,
        "sqn100": _f(pnl.mean() / sd * np.sqrt(min(100, len(t)))) if sd > 0 else None,
        "payoff": _f(aw / al) if al > 0 else None, "kelly": _f(kelly),
        "gross_per_trade": _f((pnl + fee).mean()), "cost_per_trade": _f(fee.mean()),
        "breakeven_extra_cost": _f(pnl.mean()),  # extra cost per trade that would zero the net expectancy
        "runs": runs_test(wins),
        "mae": _l([x.get("mae", 0.0) for x in t]), "mfe": _l([x.get("mfe", 0.0) for x in t]), "pnl": _l(pnl),
        "hour_weekday": [{"day": int(d), "hour": int(h), "pnl": _f(v["sum"]), "n": int(v["count"])} for (d, h), v in hw.iterrows()],
    }


# ---------------------------------------------------------------- Newey-West regression (Newey & West 1987)
def nw_lag(t: int) -> int:
    """Newey-West (1994) plug-in rule L = floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (t / 100.0) ** (2 / 9)))


def ols_nw(y: np.ndarray, x: np.ndarray, lag: Optional[int] = None) -> Dict[str, Any]:
    """y = a + b x + e. HAC covariance (X'X)^-1 S (X'X)^-1, S = G0 + sum_l w_l (G_l + G_l'),
    G_l = sum_t u_t u_{t-l}', u_t = x_t e_t, Bartlett w_l = 1 - l/(L+1)."""
    from scipy.linalg import solve_triangular
    t = len(y)
    X = np.column_stack([np.ones(t), x])
    L = nw_lag(t) if lag is None else lag
    # QR instead of inv(X'X): X = QR, b = R^-1 Q'y, (X'X)^-1 = R^-1 R^-T. Condition number is that of X, not X'X squared.
    Q, R = np.linalg.qr(X)
    d = np.abs(np.diag(R))
    if t < 3 or d.min() <= 1e-12 * d.max():  # x constant in this window: slope not identified
        nan = float("nan")
        return {"alpha": nan, "beta": nan, "se_alpha": nan, "se_beta": nan, "t_alpha": nan, "t_beta": nan, "lag": L, "r2": nan}
    coef = solve_triangular(R, Q.T @ y)
    e = y - X @ coef
    u = X * e[:, None]
    s = u.T @ u
    for l in range(1, L + 1):
        g = u[l:].T @ u[:-l]
        s += (1 - l / (L + 1)) * (g + g.T)
    rinv = solve_triangular(R, np.eye(2))
    se = np.sqrt(np.maximum(np.diag(rinv @ (rinv.T @ s @ rinv) @ rinv.T), 0.0))
    return {"alpha": float(coef[0]), "beta": float(coef[1]), "se_alpha": float(se[0]), "se_beta": float(se[1]),
            "t_alpha": float(coef[0] / se[0]) if se[0] > 0 else np.nan, "t_beta": float(coef[1] / se[1]) if se[1] > 0 else np.nan,
            "lag": L, "r2": float(1 - e.var() / y.var()) if y.var() > 0 else np.nan}


def regression_summary(r: pd.Series, b: pd.Series, ppy: int, w: int) -> Dict[str, Any]:
    y, x = r.to_numpy(), b.to_numpy()
    full = ols_nw(y, x)
    lo, hi = np.full(len(y), np.nan), np.full(len(y), np.nan)
    tal = np.full(len(y), np.nan)
    L = nw_lag(w)
    if len(y) >= w >= 3:
        # All windows at once. Centre the regressor: z = x - mean(x) is orthogonal to the constant, so X'X is
        # diag(w, Szz) and the HAC sandwich needs no matrix inverse. The slope and its variance are unchanged by the
        # centring; the intercept is a = a_c - b*mean(x), so Var(a) = V11 + xm^2 V22 - 2 xm V12 (same numbers as
        # ols_nw on each window; test_vectorised_rolling_regression_equals_per_window_ols_nw).
        from numpy.lib.stride_tricks import sliding_window_view
        X, Y = sliding_window_view(x, w), sliding_window_view(y, w)
        xm, ym = X.mean(axis=1, keepdims=True), Y.mean(axis=1, keepdims=True)
        z = X - xm
        szz = (z * z).sum(axis=1)
        ok = szz > 1e-24 * np.maximum((X * X).sum(axis=1), 1e-300)   # same rank test as ols_nw (R diagonal)
        szz_safe = np.where(ok, szz, 1.0)
        beta = (z * (Y - ym)).sum(axis=1) / szz_safe
        e = (Y - ym) - beta[:, None] * z
        g = z * e
        s11, s22, s12 = (e * e).sum(axis=1), (g * g).sum(axis=1), (e * g).sum(axis=1)
        for l in range(1, L + 1):
            k = 1 - l / (L + 1)
            s11 += 2 * k * (e[:, l:] * e[:, :-l]).sum(axis=1)
            s22 += 2 * k * (g[:, l:] * g[:, :-l]).sum(axis=1)
            s12 += k * ((e[:, l:] * g[:, :-l]).sum(axis=1) + (g[:, l:] * e[:, :-l]).sum(axis=1))
        v11, v22, v12 = s11 / w ** 2, s22 / szz_safe ** 2, s12 / (w * szz_safe)
        xm1 = xm[:, 0]
        se_b = np.sqrt(np.maximum(v22, 0.0))
        se_a = np.sqrt(np.maximum(v11 + xm1 ** 2 * v22 - 2 * xm1 * v12, 0.0))
        alpha = ym[:, 0] - beta * xm1
        with np.errstate(divide="ignore", invalid="ignore"):
            t_a = np.where(se_a > 0, alpha / se_a, np.nan)
        lo[w - 1:] = np.where(ok, beta - 1.96 * se_b, np.nan)
        hi[w - 1:] = np.where(ok, beta + 1.96 * se_b, np.nan)
        tal[w - 1:] = np.where(ok, t_a, np.nan)
    return {"alpha_ann": _f(full["alpha"] * ppy), "alpha_t": _f(full["t_alpha"]), "beta": _f(full["beta"]),
            "beta_se": _f(full["se_beta"]), "beta_t": _f(full["t_beta"]), "lag": full["lag"], "r2": _f(full["r2"]),
            "rolling_beta_lo": _l(lo), "rolling_beta_hi": _l(hi), "rolling_alpha_t": _l(tal), "rolling_lag": L}


# ---------------------------------------------------------------- Basel traffic light (BCBS 1996)
def basel_traffic_light(r: pd.Series, w: int, window: int = 250) -> Dict[str, Any]:
    """99% VaR forecast from the w prior returns; exceptions counted over the last 250 forecasts.
    Zones for 250 obs at 99%: green 0-4, yellow 5-9, red >= 10."""
    fc = r.rolling(w, min_periods=w).quantile(0.01).shift(1)
    ok = fc.notna().to_numpy()
    hit = ((r.to_numpy() < fc.to_numpy()) & ok).astype(float)
    cnt = pd.Series(hit).rolling(window, min_periods=window).sum().where(pd.Series(ok).rolling(window, min_periods=window).sum() == window)
    last = cnt.dropna()
    zone = lambda c: None if c is None else ("green" if c <= 4 else "yellow" if c <= 9 else "red")
    cur = int(last.iloc[-1]) if len(last) else None
    return {"count": _l(cnt), "current": cur, "zone": zone(cur), "worst": int(last.max()) if len(last) else None,
            "share_red": _f((last >= 10).mean()) if len(last) else None}


# ---------------------------------------------------------------- 2-state Gaussian HMM (Hamilton 1989), filtered only
try:
    from numba import njit
except ImportError:  # pure-python fallback, same results
    def njit(*a, **k):
        return (lambda fn: fn) if not a or not callable(a[0]) else a[0]


@njit(cache=True)
def _filter_core(dens, P, pi0):
    T = dens.shape[0]
    f = np.empty((T, 2))
    p0, p1 = pi0[0], pi0[1]
    ll = 0.0
    for t in range(T):
        a0, a1 = p0 * dens[t, 0], p1 * dens[t, 1]
        c = a0 + a1
        if c <= 0.0:
            a0, a1, c = p0, p1, 1.0
        f[t, 0], f[t, 1] = a0 / c, a1 / c
        ll += np.log(c)
        p0 = f[t, 0] * P[0, 0] + f[t, 1] * P[1, 0]
        p1 = f[t, 0] * P[0, 1] + f[t, 1] * P[1, 1]
    return f, ll


@njit(cache=True)
def _smooth_core(f, P):
    T = f.shape[0]
    sm = np.empty_like(f)
    sm[T - 1] = f[T - 1]
    xi = np.zeros((2, 2))
    for t in range(T - 2, -1, -1):
        r = np.zeros(2)
        for j in range(2):
            pred = f[t, 0] * P[0, j] + f[t, 1] * P[1, j]
            r[j] = sm[t + 1, j] / pred if pred > 0 else 0.0
        for i in range(2):
            sm[t, i] = f[t, i] * (P[i, 0] * r[0] + P[i, 1] * r[1])
            for j in range(2):
                xi[i, j] += P[i, j] * f[t, i] * r[j]
    return sm, xi


def _hmm_filter(x, mu, sd, P, pi0):
    """Hamilton (1989) filter: p(s_t | x_1..x_t). Returns filtered probs (T,2), log-likelihood, densities."""
    dens = np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    f, ll = _filter_core(np.ascontiguousarray(dens), np.ascontiguousarray(P, dtype=float), np.asarray(pi0, float))
    return f, ll, dens


def _kim_smoother(f, P):
    """Kim (1994) smoother: p(s_t | x_1..x_T) and expected transition counts (for EM only)."""
    return _smooth_core(f, np.ascontiguousarray(P, dtype=float))


def hmm_fit(x: np.ndarray, iters: int = 50, init=None, tol: float = 1e-6):
    """Baum-Welch EM for a 2-state Gaussian HMM; state 1 = higher volatility (labels fixed by sd)."""
    if init is None:
        q = np.abs(x) > np.median(np.abs(x))
        mu = np.array([x[~q].mean(), x[q].mean()])
        sd = np.array([x[~q].std(), x[q].std()]) + 1e-12
        P = np.array([[0.95, 0.05], [0.05, 0.95]])
        pi0 = np.array([0.5, 0.5])
    else:
        mu, sd, P, pi0 = (np.array(v, float) for v in init)
    floor = 1e-4 * x.std() + 1e-12
    prev = -np.inf
    for _ in range(iters):
        f, ll, dens = _hmm_filter(x, mu, sd, P, pi0)
        g, xi = _kim_smoother(f, P)  # in-sample estimation only, never displayed
        pi0 = g[0]
        P = xi / xi.sum(axis=1, keepdims=True)
        wsum = g.sum(axis=0) + 1e-300
        mu = (g * x[:, None]).sum(axis=0) / wsum
        sd = np.maximum(np.sqrt((g * (x[:, None] - mu) ** 2).sum(axis=0) / wsum), floor)
        if ll - prev < tol:
            break
        prev = ll
    o = np.argsort(sd)
    return mu[o], sd[o], P[np.ix_(o, o)], pi0[o]


def hmm_regimes(b: pd.Series, start: int = 252, step: int = 63) -> Dict[str, Any]:
    """Out-of-sample high-vol probability: refit on an expanding window (data < k) every `step` days, then
    FILTER forward, so p_t uses only returns up to t. The schedule does not depend on series length, so adding
    data never changes earlier values. No smoothed (look-ahead) probabilities are displayed."""
    x = b.to_numpy()
    n = len(x)
    p_hi = np.full(n, np.nan)
    if n < start + 21:
        return {"p_high": _l(p_hi), "fitted": False}
    params = None
    for k in range(start, n, step):
        params = hmm_fit(x[:k], iters=50 if params is None else 15, init=params)
        mu, sd, P, pi0 = params
        f, _, _ = _hmm_filter(x[:min(n, k + step)], mu, sd, P, pi0)
        p_hi[k:min(n, k + step)] = f[k:min(n, k + step), 1]
    mu, sd, P, _ = params
    stay = np.diag(P)
    with np.errstate(divide="ignore"):  # a state that is never left has no finite expected duration -> None
        duration = np.where(stay < 1, 1 / (1 - stay), np.inf)
    return {"p_high": _l(p_hi), "fitted": True, "first": start, "refit_every": step,
            "mu": _l(mu), "sd": _l(sd), "stay": _l(stay), "expected_duration": _l(duration)}


def regime_conditional(r: pd.Series, p_high: List[Optional[float]], ppy: int) -> Dict[str, Any]:
    """Strategy stats by the regime known at the close of the PREVIOUS day (p_{t-1} > 0.5)."""
    p = pd.Series(np.array([np.nan if v is None else v for v in p_high], float), index=r.index).shift(1)
    out = {}
    for name, m in (("Calm", p <= 0.5), ("Turbulent", p > 0.5)):
        x = r[m.to_numpy()]
        out[name] = {"days": int(len(x)), "ann_return": _f(x.mean() * ppy) if len(x) else None,
                     "ann_vol": _f(x.std(ddof=1) * np.sqrt(ppy)) if len(x) > 1 else None,
                     "sharpe": _f(x.mean() / x.std(ddof=1) * np.sqrt(ppy)) if len(x) > 1 and x.std() > 0 else None}
    return out


# ---------------------------------------------------------------- edge ratio (Faith, "Way of the Turtle")
def edge_ratio(trades: List[Dict[str, Any]], entry_atr: Optional[List[float]], point_value: float) -> Dict[str, Any]:
    """E-ratio = mean(MFE / ATR_entry) / mean(|MAE| / ATR_entry); MFE/MAE in price units. >1 = favourable."""
    if not entry_atr or len(entry_atr) != len(trades):
        return {"e_ratio": None}
    mfe, mae = [], []
    for t, a in zip(trades, entry_atr):
        q = abs(t.get("qty", 0)) * point_value
        if a and a > 0 and q > 0:
            mfe.append(t.get("mfe", 0.0) / q / a)
            mae.append(abs(t.get("mae", 0.0)) / q / a)
    if len(mfe) < 5 or np.mean(mae) == 0:
        return {"e_ratio": None, "n": len(mfe)}
    return {"e_ratio": _f(np.mean(mfe) / np.mean(mae)), "mfe_atr": _f(np.mean(mfe)), "mae_atr": _f(np.mean(mae)), "n": len(mfe)}


# ---------------------------------------------------------------- AFML ch.14-15 (Lopez de Prado 2018)
def hhi(x: np.ndarray) -> Optional[float]:
    """Normalised Herfindahl of weights x/sum(x) (AFML snippet 14.3): (sum w^2 - 1/n) / (1 - 1/n); 0 = even, 1 = one bet."""
    x = np.asarray(x, float)
    n = len(x)
    if n <= 2 or x.sum() == 0:
        return None
    w = x / x.sum()
    return _f(((w ** 2).sum() - 1 / n) / (1 - 1 / n))


def implied_sharpe(p: float, n: float, win: float, loss: float) -> Optional[float]:
    """Annual SR of n bets/yr paying +win with prob p, loss (<0) otherwise (AFML 15.4):
    SR = ((win-loss)p + loss) / ((win-loss) sqrt(p(1-p))) * sqrt(n)."""
    d = win - loss
    if d <= 0 or not 0 < p < 1:
        return None
    return float(((d * p + loss) / (d * np.sqrt(p * (1 - p)))) * np.sqrt(n))


def implied_precision(theta: float, n: float, win: float, loss: float) -> Optional[float]:
    """Hit rate p needed for target annual SR theta (root of (n+t^2)d^2 p^2 + (2n*loss - t^2 d) d p + n loss^2 = 0)."""
    d = win - loss
    a = (n + theta ** 2) * d ** 2
    b = (2 * n * loss - theta ** 2 * d) * d
    c = n * loss ** 2
    disc = b * b - 4 * a * c
    if a <= 0 or disc < 0:
        return None
    p = (-b + np.sqrt(disc)) / (2 * a)  # the larger root is the one with positive SR
    return float(p) if 0 <= p <= 1 else None


def strategy_risk(trades: List[Dict[str, Any]], targets=(0.5, 1.0, 2.0)) -> Dict[str, Any]:
    """Per-bet returns = return on equity at entry. P(failure) = P(true hit rate < p needed for target SR),
    from the Jeffreys posterior Beta(k + 1/2, n - k + 1/2) of the true hit rate given k wins in n bets (AFML 15.5
    bootstraps this; the printed snippet uses p(1-p) as a std and drops 1/n, which we do not copy)."""
    if len(trades) < 10:
        return {"n": len(trades)}
    rr = np.array([t.get("return_on_equity_pct", 0.0) for t in trades], float) / 100
    t0 = min(t["entry_unix"] for t in trades)
    t1 = max(t["exit_unix"] for t in trades)
    years = max((t1 - t0) / (365.25 * 86400), 1e-9)
    n_yr = len(rr) / years
    wins, losses = rr[rr > 0], rr[rr <= 0]  # AFML counts zero as a loss
    if len(wins) == 0 or len(losses) == 0 or losses.mean() == 0:
        return {"n": len(rr), "bets_per_year": _f(n_yr)}
    p, pw, pl = len(wins) / len(rr), wins.mean(), losses.mean()
    k = len(wins)
    rows = []
    for th in targets:
        need = implied_precision(th, n_yr, pw, pl)
        # failure prob = posterior P(true hit rate < need)
        fail = None if need is None else _f(stats.beta.cdf(need, k + 0.5, len(rr) - k + 0.5))  # Jeffreys posterior
        rows.append({"target_sr": th, "needed_hit_rate": _f(need), "p_failure": fail})
    return {"n": len(rr), "bets_per_year": _f(n_yr), "hit_rate": _f(p), "avg_win": _f(pw), "avg_loss": _f(pl),
            "implied_sr": _f(implied_sharpe(p, n_yr, pw, pl)), "breakeven_hit_rate": _f(-pl / (pw - pl)),
            "targets": rows,
            "hhi_pos": hhi(rr[rr >= 0]), "hhi_neg": hhi(rr[rr < 0]),
            "hhi_time": hhi(pd.Series(1, index=pd.to_datetime([t["entry_unix"] for t in trades], unit="s").to_period("M")).groupby(level=0).sum().to_numpy())}


def episode_quantiles(wealth: np.ndarray, dates: List[str], q: float = 0.95) -> Dict[str, Any]:
    """AFML 14.4 style: one max drawdown and one time-under-water per high-water-mark episode, then the q-quantile."""
    hwm = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]  # the start (1.0) is the first high-water mark
    dd, tuw, i, n = [], [], 0, len(wealth)
    while i < n:
        if wealth[i] < hwm[i]:
            j = i
            while j < n and wealth[j] < hwm[i]:
                j += 1
            dd.append(1 - wealth[i:j].min() / hwm[i])
            # from the last day at the high (the first day itself when the loss starts on day 1) to the recovery day
            tuw.append((pd.Timestamp(dates[min(j, n - 1)]) - pd.Timestamp(dates[max(i - 1, 0)])).days)
            i = j
        else:
            i += 1
    open_ep = bool(n and wealth[-1] < hwm[-1])  # hwm includes the start, so an account below 1.0 is open too
    return {"episodes": len(dd), "dd_q": _f(np.quantile(dd, q)) if dd else None,
            "tuw_q_days": _f(np.quantile(tuw, q)) if tuw else None, "last_open": open_ep}


# ---------------------------------------------------------------- continuous Kelly (Thorp 2006; Chan 2008 ch.6)
def kelly_continuous(r: np.ndarray, ppy: int) -> Dict[str, Any]:
    """f* = m / s^2 (rf = 0): leverage on the CURRENT exposure that maximises g(f) = f m - f^2 s^2 / 2.
    g(f*) = S^2/2 per period; half Kelly keeps 3/4 of the growth with half the volatility."""
    m, s2 = r.mean(), r.var(ddof=1)
    if s2 <= 0:
        return {"f": None}
    f = m / s2
    g = lambda k: (k * m - 0.5 * k * k * s2) * ppy
    return {"f": _f(f), "half_f": _f(f / 2), "g_now": _f(g(1.0)), "g_full": _f(g(f)), "g_half": _f(g(f / 2)),
            "sharpe": _f(m / np.sqrt(s2) * np.sqrt(ppy))}


# ---------------------------------------------------------------- EVT peaks-over-threshold (McNeil & Frey 2000)
def evt_var(r: np.ndarray, q: float = 0.99, u_q: float = 0.95) -> Dict[str, Any]:
    """GPD fitted to losses above the u_q quantile: VaR_q = u + b/xi*(((N/Nu)(1-q))^-xi - 1),
    ES_q = (VaR_q + b - xi*u)/(1 - xi) for xi < 1 (xi -> 0 limit: u - b*ln((N/Nu)(1-q)))."""
    L = -np.asarray(r, float)
    u = np.quantile(L, u_q)
    y = L[L > u] - u
    if len(y) < 20 or u <= 0:
        return {"q": q, "var": None, "n_tail": int(len(y))}
    xi, _, b = stats.genpareto.fit(y, floc=0)
    k = len(L) / len(y) * (1 - q)
    var = u - b * np.log(k) if abs(xi) < 1e-8 else u + b / xi * (k ** (-xi) - 1)
    es = (var + b - xi * u) / (1 - xi) if xi < 1 else np.inf
    return {"q": q, "var": _f(-var), "es": _f(-es), "xi": _f(xi), "beta": _f(b), "threshold": _f(-u), "n_tail": int(len(y))}


# ---------------------------------------------------------------- square-root impact (Bouchaud et al.; "double square-root law")
def sqrt_impact(trades: List[Dict[str, Any]], day_sigma: List[Optional[float]], day_part: List[Optional[float]],
                point_value: float, y: float = 1.0) -> Dict[str, Any]:
    """Estimated impact per fill: I = Y * sigma_D * sqrt(Q / V_D) (fraction of price), sigma_D = (H-L)/Open of the
    PRIOR day, Q/V_D = order size over the prior day's volume. Round trip = entry + exit. Y ~ O(1), a parameter."""
    cost, frac = [], []
    for t, s, p in zip(trades, day_sigma, day_part):
        if s is None or p is None or p < 0:
            continue
        i = y * s * np.sqrt(p)
        cost.append(2 * i * abs(t["qty"]) * t["entry_price"] * point_value)
        frac.append(p)
    if not cost:
        return {"n": 0}
    cost = np.array(cost)
    gross = sum(t["pnl"] + t.get("commission", 0.0) for t in trades)
    return {"n": len(cost), "y": y, "total": _f(cost.sum()), "per_trade": _f(cost.mean()),
            "median_participation": _f(np.median(frac)), "max_participation": _f(np.max(frac)),
            "share_of_gross": _f(cost.sum() / abs(gross)) if gross else None}


# ---------------------------------------------------------------- serial dependence (Tsay 2010, ch.2-3)
def ljung_box(x: np.ndarray, m: Optional[int] = None) -> Dict[str, Any]:
    """Q(m) = T(T+2) sum_{k=1..m} rho_k^2 / (T-k) ~ chi2(m); default m ~ ln(T) (Tsay)."""
    x = np.asarray(x, float) - np.mean(x)
    T = len(x)
    m = m or max(1, int(round(np.log(T))))
    d = (x ** 2).sum()
    if d == 0 or T <= m + 1:
        return {"m": m, "q": None, "p": None}
    rho = np.array([(x[k:] * x[:-k]).sum() / d for k in range(1, m + 1)])
    q = T * (T + 2) * np.sum(rho ** 2 / (T - np.arange(1, m + 1)))
    return {"m": m, "q": _f(q), "p": _f(stats.chi2.sf(q, m)), "acf": _l(rho), "band": _f(1.96 / np.sqrt(T))}


def arch_lm(r: np.ndarray, m: Optional[int] = None) -> Dict[str, Any]:
    """Engle (1982): regress r_t^2 on m own lags; LM = (T-m) R^2 ~ chi2(m). (Tsay prints an F statistic that is
    F(m, T-2m-1), not chi2(m); we report the LM form.)"""
    a = (np.asarray(r, float) - np.mean(r)) ** 2
    T = len(a)
    m = m or max(1, int(round(np.log(T))))
    if T <= 2 * m + 2 or a.var() == 0:
        return {"m": m, "lm": None, "p": None}
    y = a[m:]
    X = np.column_stack([np.ones(T - m)] + [a[m - k:T - k] for k in range(1, m + 1)])
    if y.var() == 0:  # constant squared returns: nothing to regress
        return {"m": m, "lm": None, "p": None}
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1 - e.var() / y.var()
    lm = (T - m) * r2
    return {"m": m, "lm": _f(lm), "p": _f(stats.chi2.sf(lm, m))}


# ---------------------------------------------------------------- win-rate interval (Casella & Berger 10.4.7, ex.9.21)
def win_rate_ci(k: int, n: int, conf: float = 0.95) -> Dict[str, Any]:
    if n == 0:
        return {"n": 0}
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    a = 1 - conf
    cp_lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    cp_hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return {"k": k, "n": n, "p": _f(p), "wilson": [_f(c - h), _f(c + h)], "clopper_pearson": [_f(cp_lo), _f(cp_hi)]}
