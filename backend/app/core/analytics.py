"""Tear-sheet analytics from daily equity, a benchmark close and the trade list.

Ported from quantjourney-bt (portfolio_plots.py: drawdown recovery, time under water,
rolling VaR/CVaR, return quantiles, benchmark regimes) and standard references:
  Sortino & Price (1994) downside deviation; Jensen (1968) alpha; Keating & Shadwick (2002) Omega;
  historical VaR / Expected Shortfall (Acerbi & Tasche 2002); Jarque & Bera (1980) normality test.
Everything returns plain lists so it can go straight to JSON. Benchmark = buy & hold of the same data.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app.core import analytics_stats as S

TD = 252  # trading days per year (daily series)

# Named stress windows (start, end inclusive). Dates from the usual crisis chronologies.
CRISES = [
    ("GFC (Lehman)", "2008-09-01", "2009-03-09"),
    ("Flash Crash 2010", "2010-04-23", "2010-07-02"),
    ("US Downgrade / Euro 2011", "2011-07-22", "2011-10-03"),
    ("Taper Tantrum 2013", "2013-05-22", "2013-06-24"),
    ("China Deval 2015", "2015-08-10", "2015-09-29"),
    ("Oil / China 2016", "2015-12-29", "2016-02-11"),
    ("Volmageddon 2018", "2018-01-26", "2018-02-08"),
    ("Q4 2018 Selloff", "2018-10-03", "2018-12-24"),
    ("COVID Crash", "2020-02-19", "2020-03-23"),
    ("2022 Rate Hikes", "2022-01-03", "2022-10-12"),
    ("SVB 2023", "2023-03-08", "2023-03-17"),
    ("Yen Carry Unwind 2024", "2024-07-16", "2024-08-05"),
    ("Tariff Shock 2025", "2025-04-02", "2025-04-08"),
]


def _f(x) -> Optional[float]:
    x = float(x)
    return float(f"{x:.7g}") if np.isfinite(x) else None  # 7 significant digits keeps tiny daily returns exact enough


def _l(a) -> List[Optional[float]]:
    return [_f(v) for v in np.asarray(a, dtype=float)]


def _hwm(wealth: np.ndarray, start: float = 1.0) -> np.ndarray:
    """High-water mark that includes the starting value: a loss on the first day is a drawdown too."""
    return np.maximum.accumulate(np.concatenate(([start], wealth)))[1:]


def _drawdown(wealth: np.ndarray, start: float = 1.0) -> np.ndarray:
    return wealth / _hwm(wealth, start) - 1.0


def drawdown_events(dd: np.ndarray, dates: List[str], max_events: int = 12) -> Dict[str, Any]:
    """Peak-to-recovery episodes (quantjourney plot_drawdown_recovery_analysis)."""
    ev, start, trough, depth = [], None, None, 0.0
    for i, v in enumerate(dd):
        if v >= -1e-10:
            if start is not None:
                ev.append({"start": dates[start], "trough": dates[trough], "end": dates[i],
                           "depth": depth, "days": i - start, "open": False})
                start = None
            continue
        if start is None:
            start, trough, depth = i, i, float(v)
        elif v < depth:
            trough, depth = i, float(v)
    if start is not None:
        ev.append({"start": dates[start], "trough": dates[trough], "end": None,
                   "depth": depth, "days": len(dd) - start, "open": True})
    ev = [e for e in ev if e["open"] or abs(e["depth"]) >= 0.005 or e["days"] >= 5]
    done = [e["days"] for e in ev if not e["open"]]
    shown = sorted(sorted(ev, key=lambda e: (e["days"], -e["depth"]), reverse=True)[:max_events],
                   key=lambda e: e["start"])
    for e in shown:
        e["depth"] = _f(e["depth"])
    return {"events": shown, "count": len(ev), "median_recovery_days": _f(np.median(done)) if done else None}


def time_underwater(wealth: np.ndarray) -> Dict[str, Any]:
    under = wealth < _hwm(wealth) * (1 - 1e-10)
    tuw = np.zeros(len(wealth), dtype=int)
    runs, c = [], 0
    for i, u in enumerate(under):
        c = c + 1 if u else 0
        tuw[i] = c
        if c and (i == len(under) - 1 or not under[i + 1]):
            runs.append(c)
    return {"days": tuw.tolist(), "longest": int(tuw.max(initial=0)), "current": int(tuw[-1]) if len(tuw) else 0,
            "share": _f(under.mean()) if len(under) else None, "median_run": _f(np.median(runs)) if runs else None}


def _roll_dd_cvar(x: np.ndarray, w: int):
    """Max drawdown and 5% CVaR of every w-day window, all windows at once (a matrix of sliding windows).
    Drawdown: each window starts at its own peak 1.0. CVaR: mean of the returns at or below the window's 5% quantile."""
    from numpy.lib.stride_tricks import sliding_window_view
    mdd, cvar = np.full(len(x), np.nan), np.full(len(x), np.nan)
    if len(x) < w or w < 1:
        return mdd, cvar
    win = sliding_window_view(x, w)
    wl = np.cumprod(1 + win, axis=1)
    mdd[w - 1:] = (wl / np.maximum.accumulate(np.maximum(wl, 1.0), axis=1) - 1).min(axis=1)
    tail = win <= np.quantile(win, 0.05, axis=1)[:, None]
    cvar[w - 1:] = (win * tail).sum(axis=1) / tail.sum(axis=1)
    return mdd, cvar


def rolling_stats(r: pd.Series, b: pd.Series, w: int, TD: int = TD) -> Dict[str, Any]:
    roll = r.rolling(w, min_periods=w)
    mean, sd = roll.mean(), roll.std()
    dsd = np.sqrt((np.minimum(r, 0.0) ** 2).rolling(w, min_periods=w).mean())  # Sortino & Price downside dev, MAR 0
    var = roll.quantile(0.05)

    roll_mdd, roll_cvar = _roll_dd_cvar(r.to_numpy(), w)

    cov = r.rolling(w, min_periods=w).cov(b)
    beta = cov / b.rolling(w, min_periods=w).var()
    alpha = (mean - beta * b.rolling(w, min_periods=w).mean()) * TD  # Jensen alpha, rf = 0, annualised
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "window": w,
            "sharpe": _l(mean / sd * np.sqrt(TD)),
            "sortino": _l(mean / dsd * np.sqrt(TD)),
            "volatility": _l(sd * np.sqrt(TD)),
            "max_dd": _l(roll_mdd),
            "var95": _l(var),
            "cvar95": _l(roll_cvar),
            "beta": _l(beta),
            "alpha": _l(alpha),
            "skew": _l(roll.skew()),
            "kurt": _l(roll.kurt()),  # excess kurtosis
        }


def regimes(close: pd.Series, smooth: int = 21) -> List[str]:
    """Bull / Sideways / Bear from the benchmark (quantjourney _benchmark_regime_series, daily)."""
    sma = close.rolling(200, min_periods=120).mean()
    mom = close.pct_change(63)
    code = pd.Series(0.0, index=close.index)
    code[(close > sma) & (mom > 0.03)] = 1
    code[(close < sma) & (mom < -0.03)] = -1
    code = code.rolling(smooth, min_periods=7).median().round().fillna(code)
    code[sma.isna() | mom.isna()] = np.nan  # not enough history yet: unknown, not "Sideways"
    return [None if pd.isna(v) else {1.0: "Bull", 0.0: "Sideways", -1.0: "Bear"}[v] for v in code]


def omega_curve(r: np.ndarray, n: int = 61) -> Dict[str, Any]:
    """Omega(L) = E[(r-L)+] / E[(L-r)+]  (Keating & Shadwick 2002)."""
    lo, hi = np.quantile(r, [0.02, 0.98])
    th = np.linspace(min(lo, 0), max(hi, 0), n)
    up = np.array([np.maximum(r - t, 0).mean() for t in th])
    dn = np.array([np.maximum(t - r, 0).mean() for t in th])
    with np.errstate(divide="ignore", invalid="ignore"):
        om = up / dn
    o0 = np.maximum(r, 0).mean() / np.maximum(-r, 0).mean() if (r < 0).any() else None
    return {"threshold": _l(th), "omega": _l(om), "omega_at_0": _f(o0) if o0 is not None else None}


def horizon_profile(wealth: np.ndarray, horizons=(1, 5, 21, 63, 126, 252, 504)) -> List[Dict[str, Any]]:
    """Empirical distribution of overlapping h-day compounded returns."""
    out = []
    for h in horizons:
        if len(wealth) <= h + 1:
            break
        x = wealth[h:] / wealth[:-h] - 1
        q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
        out.append({"days": h, "mean": _f(x.mean()), "p5": _f(q[0]), "p25": _f(q[1]), "p50": _f(q[2]),
                    "p75": _f(q[3]), "p95": _f(q[4]), "win": _f((x > 0).mean())})
    return out


def _box(x: np.ndarray) -> Optional[Dict[str, Any]]:
    if len(x) < 2:
        return None
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    inside = x[(x >= q1 - 1.5 * iqr) & (x <= q3 + 1.5 * iqr)]
    return {"n": int(len(x)), "min": _f(x.min()), "q1": _f(q1), "median": _f(med), "q3": _f(q3), "max": _f(x.max()),
            "lo": _f(inside.min()), "hi": _f(inside.max()), "mean": _f(x.mean())}


def distribution(r: np.ndarray, bins: int = 60) -> Dict[str, Any]:
    from scipy import stats
    counts, edges = np.histogram(r, bins=bins)
    q = np.quantile(r, 0.05)
    jb = stats.jarque_bera(r) if len(r) > 7 else None
    return {"counts": counts.tolist(), "edges": _l(edges), "mean": _f(r.mean()), "std": _f(r.std(ddof=1)),
            "skew": _f(stats.skew(r)), "kurt": _f(stats.kurtosis(r)), "var95": _f(q), "cvar95": _f(r[r <= q].mean()),
            "best": _f(r.max()), "worst": _f(r.min()), "jb_p": _f(jb.pvalue) if jb is not None else None}


def trade_analytics(trades: List[Dict[str, Any]], point_value: float) -> Dict[str, Any]:
    if not trades:
        return {"n": 0}
    pnl = np.array([t["pnl"] for t in trades], float)
    fee = np.array([t.get("commission", 0.0) for t in trades], float)
    hold = np.array([(t["exit_unix"] - t["entry_unix"]) / 3600.0 for t in trades], float)  # hours
    size = np.array([abs(t["qty"] * t["entry_price"]) * point_value for t in trades], float)
    order = np.argsort([t["exit_unix"] for t in trades], kind="stable")
    month = pd.to_datetime([trades[i]["entry_unix"] for i in range(len(trades))], unit="s").strftime("%Y-%m")
    freq = pd.Series(1, index=month).groupby(level=0).sum()
    span = pd.period_range(min(freq.index), max(freq.index), freq="M").strftime("%Y-%m")
    freq = freq.reindex(span, fill_value=0)  # months without trades count as 0, otherwise the average is inflated
    cnt, edges = np.histogram(pnl, bins=min(60, max(10, len(pnl) // 5)))
    return {
        "n": len(trades),
        "pnl_hist": {"counts": cnt.tolist(), "edges": _l(edges), "mean": _f(pnl.mean()), "median": _f(np.median(pnl))},
        "cum_pnl": {"time": [int(trades[i]["exit_unix"]) for i in order], "pnl": _l(np.cumsum(pnl[order]))},
        "cum_cost": _l(np.cumsum(fee[order])),
        "total_cost": _f(fee.sum()),
        # costs as a share of gross |P&L| before costs: sum(fee) / sum(|pnl + fee|)
        "cost_share": _f(fee.sum() / np.abs(pnl + fee).sum()) if np.abs(pnl + fee).sum() else None,
        "holding_hours": {"values": _l(hold), "mean": _f(hold.mean()), "median": _f(np.median(hold))},
        "notional": {"values": _l(size), "mean": _f(size.mean()), "median": _f(np.median(size)),
                     "p90": _f(np.quantile(size, 0.9)), "p99": _f(np.quantile(size, 0.99))},
        "monthly_count": {"month": freq.index.tolist(), "count": freq.astype(int).tolist(), "mean": _f(freq.mean())},
    }


def tear_sheet(days, equity, bench_close, trades, initial_capital: float, point_value: float = 1.0,
               entry_atr=None, impact_inputs=None, bench_start: Optional[float] = None) -> Dict[str, Any]:
    """days: yyyymmdd ints (end of trade day); equity, bench_close: same length.
    bench_start: close of the first bar of the data, so buy & hold here equals the KPI (last close / first close);
    without it the benchmark starts at the first day's close. Open positions are not trades yet and are left out."""
    trades = [t for t in trades if not t.get("open")]
    idx = pd.DatetimeIndex(pd.to_datetime([str(int(d)) for d in days], format="%Y%m%d"))
    eq = np.asarray(equity, float)
    if len(eq) < 3:
        return {"error": "Need at least 3 trade days for analytics."}
    if not np.all(eq > 0):
        return {"error": "Equity reached zero or below (account wiped out), so returns are undefined. "
                         "Use more capital or a smaller size to see analytics."}
    # a missing benchmark quote means the price did not change that day (carry the last close)
    bench_close = pd.Series(np.asarray(bench_close, float)).ffill().bfill().to_numpy()
    wealth = eq / initial_capital
    r = pd.Series(np.diff(np.concatenate([[1.0], wealth])) / np.concatenate([[1.0], wealth[:-1]]), index=idx)
    bc = pd.Series(np.asarray(bench_close, float), index=idx)
    b0 = float(bench_start) if bench_start else float(bc.iloc[0])
    bwealth = (bc / b0).to_numpy()
    b = pd.Series(np.diff(np.concatenate(([1.0], bwealth))) / np.concatenate(([1.0], bwealth[:-1])), index=idx)
    dates = idx.strftime("%Y-%m-%d").tolist()
    dd, bdd = _drawdown(wealth), _drawdown(bwealth)
    n = len(r)
    from backend.app.core.confidence import days_per_year
    TD = days_per_year(days)  # observed trade days per year, same convention as the confidence report
    w = int(round(TD)) if n >= 2 * TD else max(20, n // 4)

    comp = lambda s: (1 + s).prod() - 1
    monthly = r.groupby([idx.year, idx.month]).apply(comp)
    years = sorted({y for y, _ in monthly.index})
    heat = [[_f(monthly.get((y, m), np.nan)) for m in range(1, 13)] for y in years]
    annual = r.groupby(idx.year).apply(comp)
    bannual = b.groupby(idx.year).apply(comp)

    periods = {"Daily": r, "Weekly": r.resample("W").apply(comp), "Monthly": r.resample("ME").apply(comp),
               "Quarterly": r.resample("QE").apply(comp), "Yearly": r.resample("YE").apply(comp)}

    crises = []
    for name, s, e in CRISES:
        m = (idx >= s) & (idx <= e)
        if m.sum() >= 2:
            crises.append({"name": name, "start": s, "end": e, "days": int(m.sum()),
                           "strategy": _f(comp(r[m])), "benchmark": _f(comp(b[m])),
                           "strategy_dd": _f(min(0.0, _drawdown(np.cumprod(1 + r[m].to_numpy())).min()))})
    reg = regimes(bc)
    known = [x for x in reg if x is not None]
    lab = np.array(reg, dtype=object)
    # share of days WITH a regime; strategy return is measured on the day after the regime is known (no look-ahead)
    prev = np.r_[None, lab[:-1]]
    by_reg = {k: {"share": _f(np.mean([x == k for x in known])) if known else None,
                  "ann_return": _f(r[prev == k].mean() * TD) if (prev == k).any() else None,
                  "days": int((prev == k).sum())}
              for k in ("Bull", "Sideways", "Bear")}

    rel = (wealth / bwealth) - 1
    hmm = S.hmm_regimes(b)
    return {
        "dates": dates,
        "benchmark_name": "Buy & hold (same data)",
        "wealth": _l(wealth), "benchmark_wealth": _l(bwealth),
        "log_wealth": _l(np.log(wealth)), "relative": _l(rel),
        "drawdown": _l(dd), "benchmark_drawdown": _l(bdd),
        "monthly_heatmap": {"years": years, "values": heat},
        "annual": {"years": [int(y) for y in annual.index], "strategy": _l(annual), "benchmark": _l(bannual.reindex(annual.index))},
        "quantiles": {k: _box(v.to_numpy()) for k, v in periods.items()},
        "distribution": distribution(r.to_numpy()),
        "drawdown_events": drawdown_events(dd, dates),
        "time_underwater": time_underwater(wealth),
        "rolling": rolling_stats(r, b, w, TD), "periods_per_year": TD,
        "regimes": reg, "regime_stats": by_reg,
        "crises": crises,
        "omega": omega_curve(r.to_numpy()),
        "horizons": horizon_profile(np.concatenate(([1.0], wealth))),  # windows start at the initial capital
        "trades": trade_analytics(trades, point_value),
        # research upgrades (analytics_stats.py)
        "sharpe_bands": S.sharpe_bands(r, w, TD),
        "sharpe_full": {"sr": _f(r.mean() / r.std() * np.sqrt(TD)) if r.std() > 0 else None, "se": _f(S.sr_se(r.to_numpy()) * np.sqrt(TD))},
        "ewma_vol": S.ewma_vol(r, TD),
        "var_backtest": S.var_backtest(r, w),
        "var_models": S.var_models(r.to_numpy()),
        "qq": {**S.qq_points(S.active(r.to_numpy())), "active_only": len(S.active(r.to_numpy())) < n},
        "hill": S.hill(S.active(r.to_numpy())),
        "horizon_ci": {str(h): v for h, v in S.stationary_bootstrap_horizons(
            r.to_numpy(), [x["days"] for x in horizon_profile(np.concatenate(([1.0], wealth)))], reps=200).items()},
        "drawdown_metrics": S.drawdown_metrics(wealth, TD),
        "relative_stats": S.relative_stats(r, b, TD),
        "trade_stats": {**S.trade_stats_plus(trades), "edge": S.edge_ratio(trades, entry_atr, point_value)},
        "regression": S.regression_summary(r, b, TD, w),
        "basel": S.basel_traffic_light(r, w),
        "strategy_risk": S.strategy_risk(trades),
        "kelly": S.kelly_continuous(r.to_numpy(), TD),
        "serial": {"returns": S.ljung_box(r.to_numpy()), "squared": S.ljung_box(r.to_numpy() ** 2),
                   "arch": S.arch_lm(r.to_numpy())},
        "win_ci": S.win_rate_ci(sum(1 for t in trades if t["pnl"] > 0), len(trades)),
        "evt": S.evt_var(r.to_numpy()),
        "impact": S.sqrt_impact(trades, *impact_inputs, point_value) if impact_inputs else {"n": 0},
        "episodes": S.episode_quantiles(wealth, dates),
        "hmm": hmm,
        "hmm_conditional": S.regime_conditional(r, hmm["p_high"], TD) if hmm["fitted"] else None,
    }
