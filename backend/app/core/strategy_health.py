"""Is each strategy in the book still working, and what does it add? (reports/Mô hình thống kê cho backtest.md)

kalman_edge     local-level model (Harvey 1989; Durbin & Koopman 2012): daily P&L x_t = mu_t + e_t, mu_t = mu_{t-1} + w_t.
                The filter gives today's edge mu_T with its standard error, using only past days. The signal-to-noise
                ratio q = var(w)/var(e) is chosen by maximum likelihood on a grid (q = 0 is a constant edge).
markov_streaks  first-order Markov chain on win/loss days (Markov 1906): P(win | win) vs P(win | loss), chi-square
                test of independence. Dependence means streaks are longer (or shorter) than coin flips: it changes
                drawdown and prop-account risk, which the i.i.d. Monte Carlo would miss.
hmm (reused)    2-state Gaussian HMM (Hamilton 1989) from analytics_stats: filtered probability of the high-vol state now.
portfolio_health per strategy: correlation with the rest of the book (not with the total, which includes itself),
                share of portfolio variance cov(x_i, P) / var(P), recent 60 days vs history, drawdown now vs worst,
                Kalman edge now, streak dependence, HMM state, and a status:
                stop   live drawdown >= 1.5x the worst before (live-stop rule) or Kalman edge < 0 with z < -2
                watch  Kalman edge < 0, the last 60 days below the history mean by > 2 standard errors, or a new worst drawdown
                ok     otherwise
"""
import math
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import chi2_contingency


def _kf(x: np.ndarray, q: float, r: float):
    n = len(x)
    m, p = float(x[: min(20, n)].mean()), float(r)  # diffuse-ish start from the first days
    mu, var, ll = np.empty(n), np.empty(n), 0.0
    for t in range(n):
        p_pred = p + q
        f = p_pred + r
        v = x[t] - m
        ll += -0.5 * (math.log(2 * math.pi * f) + v * v / f)
        k = p_pred / f
        m, p = m + k * v, (1 - k) * p_pred
        mu[t], var[t] = m, p
    return mu, var, ll


def kalman_edge(x: Sequence[float]) -> Dict[str, Any]:
    x = np.asarray(x, dtype=float)
    r = float(x.var()) or 1.0
    best = max(((q,) + _kf(x, q * r, r) for q in (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)), key=lambda z: z[3])
    q, mu, var, _ = best
    se = math.sqrt(var[-1])
    return {"now": round(float(mu[-1]), 2), "now_lo": round(float(mu[-1] - 1.96 * se), 2),
            "now_hi": round(float(mu[-1] + 1.96 * se), 2), "z": round(float(mu[-1] / se), 2) if se > 0 else None,
            "q_ratio": q, "path": np.round(mu, 2).tolist()}


def markov_streaks(x: Sequence[float]) -> Dict[str, Any]:
    s = np.sign(np.asarray(x, dtype=float))
    s = s[s != 0]
    if len(s) < 30:
        return {"p_value": None}
    a, b = s[:-1] > 0, s[1:] > 0
    tab = np.array([[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]])
    p = float(chi2_contingency(tab)[1]) if (tab.sum(axis=0) > 0).all() and (tab.sum(axis=1) > 0).all() else 1.0
    ww = tab[0, 0] / max(tab[0].sum(), 1)
    lw = tab[1, 0] / max(tab[1].sum(), 1)
    return {"p_win_after_win": round(float(ww), 3), "p_win_after_loss": round(float(lw), 3), "p_value": round(p, 4),
            "dependent": p < 0.05}


def _dd(cum: np.ndarray):
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    d = peak - cum
    return float(d[-1]), float(d.max())


def portfolio_health(per_daily: np.ndarray, names: List[str], recent: int = 60) -> Dict[str, Any]:
    """per_daily: (k, T) daily $ P&L of each strategy as combined in the portfolio."""
    from backend.app.core.analytics_stats import _hmm_filter, hmm_fit
    X = np.atleast_2d(np.asarray(per_daily, dtype=float))
    P = X.sum(axis=0)
    var_p = float(P.var()) or 1.0
    rows = []
    for k, name in enumerate(names):
        x = X[k]
        rest = P - x
        corr_rest = float(np.corrcoef(x, rest)[0, 1]) if x.std() > 0 and rest.std() > 0 else None
        cov_share = float(np.cov(x, P, bias=True)[0, 1] / var_p)
        n_rec = min(recent, len(x) // 3)
        rec, old = x[-n_rec:], x[:-n_rec]
        se = old.std() / math.sqrt(n_rec) if len(old) > 1 else float("inf")
        z_recent = float((rec.mean() - old.mean()) / se) if se > 0 else 0.0
        dd_now, dd_max_before = _dd(np.cumsum(x))[0], _dd(np.cumsum(old))[1]
        ke = kalman_edge(x)
        hmm = None
        if len(x) >= 120 and x.std() > 0:
            mu, sd, Pm, pi0 = hmm_fit(x)
            f, _, _ = _hmm_filter(x, mu, sd, Pm, pi0)
            hmm = {"p_high_vol_now": round(float(f[-1, 1]), 3), "mean_low": round(float(mu[0]), 2),
                   "mean_high": round(float(mu[1]), 2)}
        stop = (dd_max_before > 0 and dd_now >= 1.5 * dd_max_before) or (ke["now"] < 0 and (ke["z"] or 0) < -2)
        watch = ke["now"] < 0 or z_recent < -2 or (dd_max_before > 0 and dd_now > dd_max_before)  # new worst drawdown
        rows.append({"name": name, "net": round(float(x.sum()), 2),
                     "sharpe": round(float(x.mean() / x.std() * math.sqrt(252)), 2) if x.std() > 0 else None,
                     "corr_rest": None if corr_rest is None else round(corr_rest, 3), "risk_share": cov_share,
                     "recent_days": n_rec, "recent_mean": round(float(rec.mean()), 2),
                     "history_mean": round(float(old.mean()), 2), "recent_z": round(z_recent, 2),
                     "dd_now": round(dd_now, 2), "dd_max_before": round(dd_max_before, 2), "kalman": ke,
                     "streaks": markov_streaks(x), "hmm": hmm,
                     "status": "stop" if stop else "watch" if watch else "ok"})
    return {"strategies": rows, "book": {"kalman": kalman_edge(P), "streaks": markov_streaks(P)}}
