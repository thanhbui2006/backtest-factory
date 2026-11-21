"""Strategy performance report modelled on TradingView's Strategy Tester,
extended with PSR (QuantConnect), MAE/MFE, VaR and Kelly."""
import math
from typing import Any, Dict, List, Optional

import numpy as np

SECONDS_PER_YEAR = 365.25 * 86400


def infer_periods_per_year(unix_times: np.ndarray) -> float:
    """Bars per year actually observed. Using the bar spacing instead would assume a 24/7 market and
    inflate Sharpe by sqrt(assumed/actual): x1.2 on CME futures, x2.3 on US stocks (RTH only)."""
    if len(unix_times) < 2:
        return 252.0
    elapsed = float(unix_times[-1] - unix_times[0])
    return (len(unix_times) - 1) * SECONDS_PER_YEAR / elapsed if elapsed > 0 else 252.0


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def probabilistic_sharpe(returns: np.ndarray, benchmark_sr: float = 0.0) -> float:
    """Bailey & Lopez de Prado PSR: probability that the true per-period Sharpe exceeds benchmark_sr."""
    n = len(returns)
    sd = returns.std()
    if n < 3 or sd < 1e-12:
        return 0.0
    sr = returns.mean() / sd
    z = (returns - returns.mean()) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return 0.0
    return _norm_cdf((sr - benchmark_sr) * math.sqrt(n - 1) / math.sqrt(denom))


def _moments(returns: np.ndarray):
    sd = returns.std()
    if len(returns) < 3 or sd < 1e-12:
        return 0.0, 3.0
    z = (returns - returns.mean()) / sd
    return float(np.mean(z ** 3)), float(np.mean(z ** 4))


def expected_max_normal(n: float) -> float:
    """Expected maximum of n independent standard Normals (Bailey & Lopez de Prado 2014, eq. 6 approximation).
    Between 1 and 2 it is interpolated from 0."""
    from statistics import NormalDist
    inv = NormalDist().inv_cdf
    gamma = 0.5772156649015329  # Euler-Mascheroni
    f = lambda k: (1 - gamma) * inv(1 - 1.0 / k) + gamma * inv(1 - 1.0 / (k * math.e))
    return f(n) if n >= 2 else max(0.0, n - 1.0) * f(2.0)


def deflated_sharpe(sr: float, trial_srs, n_obs: int, skew: float, kurt: float,
                    n_trials: Optional[float] = None, sr0: Optional[float] = None) -> Optional[float]:
    """Bailey & Lopez de Prado (2014) DSR: probability the best of N tried configurations has a true Sharpe
    above 0 after correcting for the N tries (the expected maximum Sharpe of N pure-noise trials).
    All Sharpes per period (not annualized); kurt is raw (3 = Normal). V = variance of the trials' Sharpes.
    n_trials: the number of independent trials (default: every trial counts as independent).
    sr0: the expected best Sharpe of the trials under no edge, when it is known directly (effective_trials
    measures it from the trials' own correlation); it replaces sqrt(V) x E[max of n_trials].
    None when fewer than 2 trials."""
    trials = np.asarray([x for x in trial_srs if x is not None and np.isfinite(x)], dtype=float)
    n = len(trials) if n_trials is None else float(n_trials)
    if n_obs < 3 or (sr0 is None and (len(trials) < 2 or n < 2)):
        return None
    if sr0 is None:
        sr0 = math.sqrt(trials.var(ddof=1)) * expected_max_normal(n)
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return None
    return _norm_cdf((sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom))


def _max_streak(flags) -> int:
    """Longest run of True values."""
    a = np.asarray(flags, dtype=bool)
    if not a.any():
        return 0
    edges = np.diff(np.concatenate(([0], a.view(np.int8), [0])))
    return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max())


def trade_stats(trades: List[Dict[str, Any]], initial_capital: float) -> Dict[str, Any]:
    pnls = np.array([t["pnl"] for t in trades], dtype=float)
    n = len(pnls)
    if n == 0:
        return {"total_trades": 0}
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]
    gross_profit, gross_loss = float(wins.sum()), float(-losses.sum())
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(-losses.mean()) if len(losses) else 0.0
    win_rate = len(wins) / n
    payoff = avg_win / avg_loss if avg_loss > 0 else 0.0
    bars = np.array([t["duration_bars"] for t in trades], dtype=float)
    win_mask = pnls > 0
    return {
        "total_trades": n,
        "winning_trades": int(len(wins)),
        "losing_trades": int(len(losses)),
        "even_trades": int(n - len(wins) - len(losses)),
        "win_rate_pct": round(win_rate * 100.0, 2),
        "net_profit": round(float(pnls.sum()), 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        # No losing trade: the ratio is undefined; reporting a capped number would be invented data.
        "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss > 0 else None,
        "avg_trade": round(float(pnls.mean()), 2),
        "avg_trade_pct": round(float(np.mean([t["pnl_pct"] for t in trades])), 3),
        "avg_trade_per_contract": round(float(np.mean([t["pnl"] / t["qty"] for t in trades if t["qty"]])), 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "ratio_avg_win_loss": round(payoff, 3),
        "largest_win": round(float(pnls.max()), 2),
        "largest_loss": round(float(pnls.min()), 2),
        "largest_win_pct_of_gross": round(float(pnls.max()) / gross_profit * 100.0, 2) if gross_profit > 0 else 0.0,
        "largest_loss_pct_of_gross": round(-float(pnls.min()) / gross_loss * 100.0, 2) if gross_loss > 0 and pnls.min() < 0 else 0.0,
        "avg_bars_in_trade": round(float(bars.mean()), 1),
        "avg_bars_in_winning": round(float(bars[win_mask].mean()), 1) if win_mask.any() else 0.0,
        "avg_bars_in_losing": round(float(bars[pnls < 0].mean()), 1) if (pnls < 0).any() else 0.0,
        "max_consecutive_wins": _max_streak(pnls > 0),
        "max_consecutive_losses": _max_streak(pnls < 0),
        "expectancy": round(float(pnls.mean()), 2),
        "kelly_pct": round((win_rate - (1 - win_rate) / payoff) * 100.0, 2) if payoff > 0 else 0.0,
        "var95_trade": round(float(-np.percentile(pnls, 5)), 2),
        "avg_mae_pct": round(float(np.mean([t["mae_pct"] for t in trades])), 3),
        "avg_mfe_pct": round(float(np.mean([t["mfe_pct"] for t in trades])), 3),
        "commission_paid": round(float(sum(t["commission"] for t in trades)), 2),
        "return_on_capital_pct": round(float(pnls.sum()) / initial_capital * 100.0, 2),
    }


def calculate_report(
    equity: np.ndarray,
    trades: List[Dict[str, Any]],
    open_trades: List[Dict[str, Any]],
    closes: np.ndarray,
    unix_times: np.ndarray,
    initial_capital: float,
    commission_paid: float,
    max_qty_held: float,
    risk_free_rate: float = 0.02,
    min_avg_trade: Optional[float] = None,
    equity_low: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if len(equity) == 0:
        return {}
    ppy = infer_periods_per_year(unix_times)
    final = float(equity[-1])
    total_return = final / initial_capital - 1.0

    prev = np.concatenate(([initial_capital], equity[:-1]))
    # Once equity is wiped out, per-bar returns are undefined; count them as 0 instead of inf.
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.where(prev > 0, np.diff(equity, prepend=initial_capital) / prev, 0.0)
    returns = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)
    excess = returns - risk_free_rate / ppy
    sd = returns.std()
    sharpe = float(excess.mean() / sd * math.sqrt(ppy)) if sd > 1e-12 else 0.0
    downside = math.sqrt(float(np.mean(np.minimum(excess, 0.0) ** 2)))
    # no losing bar: Sortino is unbounded for a gain (None = undefined), 0 when there is no gain either
    sortino = float(excess.mean() / downside * math.sqrt(ppy)) if downside > 1e-12 else (None if excess.mean() > 0 else 0.0)

    # The starting capital is the first peak: a loss on the very first bar is a drawdown too.
    peaks = np.maximum.accumulate(np.concatenate(([initial_capital], equity)))[1:]
    dd_abs = peaks - equity
    dd_pct = dd_abs / np.where(peaks == 0, 1.0, peaks)
    troughs = np.minimum.accumulate(equity)
    runup_abs = equity - troughs
    runup_pct = runup_abs / np.where(troughs == 0, 1.0, troughs)
    max_dd_duration = _max_streak(dd_abs > 1e-9)
    # Intrabar: each bar's worst mark-to-market against the highest close-equity before it
    low = equity if equity_low is None else equity_low
    prior_peak = np.maximum.accumulate(np.concatenate(([initial_capital], equity[:-1])))
    dd_intra_abs = np.maximum(prior_peak - low, dd_abs)
    dd_intra_pct = np.maximum((prior_peak - low) / np.where(prior_peak == 0, 1.0, prior_peak), dd_pct)

    years = (len(equity) - 1) / ppy  # = elapsed calendar time
    try:
        # no elapsed time: no growth rate (not -100%); a wiped-out account: -100%
        cagr = -1.0 if final <= 0 else ((final / initial_capital) ** (1.0 / years) - 1.0 if years > 0 else None)
    except OverflowError:
        cagr = None  # a gain annualized over minutes is not a meaningful growth rate
    max_dd = float(dd_pct.max())

    # a % return between non-positive prices (back-adjusted series) means nothing
    buy_hold = float(closes[-1] / closes[0] - 1.0) if closes.min() > 0 else None

    report: Dict[str, Any] = {
        "initial_capital": round(float(initial_capital), 2),
        "final_capital": round(final, 2),
        "net_profit": round(final - initial_capital, 2),
        "total_return_pct": round(total_return * 100.0, 2),
        "benchmark_return_pct": None if buy_hold is None else round(buy_hold * 100.0, 2),
        "strategy_outperformance_pct": None if buy_hold is None else round((total_return - buy_hold) * 100.0, 2),
        "cagr_pct": None if cagr is None else round(cagr * 100.0, 2),
        "max_drawdown": round(float(dd_abs.max()), 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "max_drawdown_duration_bars": int(max_dd_duration),
        "max_drawdown_intrabar": round(float(dd_intra_abs.max()), 2),
        "max_drawdown_intrabar_pct": round(float(dd_intra_pct.max()) * 100.0, 2),
        "max_runup": round(float(runup_abs.max()), 2),
        "max_runup_pct": round(float(runup_pct.max()) * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": None if sortino is None else round(sortino, 3),
        "calmar_ratio": None if cagr is None else round(cagr / max_dd, 3) if max_dd > 1e-9 else (None if cagr > 0 else 0.0),
        "psr_pct": round(probabilistic_sharpe(excess) * 100.0, 2),  # same excess returns as the Sharpe it tests
        "returns_skew": round(_moments(returns)[0], 4),
        "returns_kurtosis": round(_moments(returns)[1], 4),
        "n_returns": int(len(returns)),
        "open_pl": round(float(sum(t["pnl"] for t in open_trades)), 2),
        "open_trades": len(open_trades),
        "commission_paid": round(float(commission_paid), 2),
        "max_contracts_held": round(float(max_qty_held), 6),
        "periods_per_year": round(ppy, 1),
    }

    closed = trade_stats(trades, initial_capital)
    report.update({k: v for k, v in closed.items() if k not in ("net_profit", "commission_paid")})
    for k in ("total_trades", "winning_trades", "losing_trades"):
        report.setdefault(k, 0)
    report.setdefault("win_rate_pct", 0.0)
    report.setdefault("profit_factor", None)
    # Course rule: if the avg trade per contract is below the instrument threshold, the edge may not survive costs.
    report["min_avg_trade"] = min_avg_trade
    report["avg_trade_threshold_pass"] = (
        None if min_avg_trade is None or not trades else bool(closed["avg_trade_per_contract"] >= min_avg_trade))
    report["by_side"] = {
        "all": closed,
        "long": trade_stats([t for t in trades if t["side"] == "BUY"], initial_capital),
        "short": trade_stats([t for t in trades if t["side"] == "SHORT"], initial_capital),
    }
    return report


WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _vix_regime(level: float) -> str:
    if level is None or level != level:  # NaN: no reading that day, not a high-VIX day
        return "unknown"
    return "VIX < 15" if level < 15 else "VIX 15-25" if level <= 25 else "VIX > 25"


REGIME_ORDER = {
    "vix_regime": ("VIX < 15", "VIX 15-25", "VIX > 25", "unknown"),
    "volatility": ("Low range", "Mid range", "High range", "unknown"),
    "trend": ("Above 50-day average", "Below 50-day average", "unknown"),
    "event_day": ("Release day", "No release"),
}


def day_regimes(df, events=frozenset()) -> Dict[int, Dict[str, str]]:
    """Market state of every trade day, from completed days only: the average daily range of the 20 sessions before
    it (split into thirds of this test's own values, so the cut-offs describe this sample and are not a trading rule),
    the previous close against the average of the 50 closes before the day, and whether a high-impact release falls
    on the day (the calendar is public beforehand)."""
    import pandas as pd

    d = df.groupby("trade_day", sort=True).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    rng = (d["high"] - d["low"]).rolling(20).mean().shift(1)
    lo, hi = rng.quantile(1 / 3), rng.quantile(2 / 3)
    prev, avg = d["close"].shift(1), d["close"].rolling(50).mean().shift(1)
    out = {}
    for day, r, p, a in zip(d.index, rng, prev, avg):
        out[int(day)] = {
            "volatility": "unknown" if pd.isna(r) else "Low range" if r <= lo else "High range" if r > hi else "Mid range",
            "trend": "unknown" if pd.isna(a) else "Above 50-day average" if p > a else "Below 50-day average",
            "event_day": "Release day" if int(day) in events else "No release",
        }
    return out


def breakdown(trades: List[Dict[str, Any]], initial_capital: float, vix=None, df=None,
              events=frozenset()) -> Dict[str, List[Dict[str, Any]]]:
    """Closed-trade stats grouped by entry year, weekday, hour, (optionally) VIX regime and, with the bars in `df`,
    the market state of the entry's trade day (day_regimes). The VIX level for a trade is the last close strictly
    before its entry day: that day's close is not known yet when the trade opens."""
    import pandas as pd

    closed = [t for t in trades if not t["open"]]
    entries = pd.to_datetime([t["entry_time"] for t in closed])
    keys = {
        "year": [str(e.year) for e in entries],
        "weekday": [WEEKDAYS[e.weekday()] for e in entries],
        "hour": [f"{e.hour:02d}" for e in entries],
    }
    if vix is not None and len(vix):
        dates = pd.to_datetime(vix["dt"]).dt.normalize().to_numpy()
        closes = vix["close"].to_numpy()
        pos = np.searchsorted(dates, entries.normalize().to_numpy(), side="left") - 1
        keys["vix_regime"] = [_vix_regime(closes[p]) if p >= 0 else "unknown" for p in pos]
    if df is not None and len(df) and closed:
        regimes = day_regimes(df, events)
        day_of = dict(zip(df["timestamp"].astype(str), df["trade_day"]))  # an evening CME bar belongs to the next day
        days = [regimes.get(int(day_of[t["entry_time"]])) if t["entry_time"] in day_of else None for t in closed]
        for name in ("volatility", "trend") + (("event_day",) if events else ()):
            keys[name] = [d[name] if d else "unknown" for d in days]

    order = {"weekday": WEEKDAYS, **REGIME_ORDER}
    out = {}
    for name, labels in keys.items():
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for label, t in zip(labels, closed):
            groups.setdefault(label, []).append(t)
        ranked = sorted(groups, key=lambda g: order[name].index(g) if name in order else g)
        out[name] = [{"group": g, **{k: trade_stats(groups[g], initial_capital)[k] for k in (
            "total_trades", "net_profit", "win_rate_pct", "profit_factor", "avg_trade")}} for g in ranked]
    return out


def yearly_table(equity: np.ndarray, unix_times: np.ndarray, trades: List[Dict[str, Any]],
                 initial_capital: float, point_value: float = 1.0) -> List[Dict[str, Any]]:
    """Per calendar year, BRAIN-style, all in book-size terms (initial capital):
    returns = year P&L / capital, drawdown = worst peak-to-trough inside the year / capital,
    turnover = traded notional per bar-day / capital, margin = P&L per $ traded (bps),
    fitness = sharpe * sqrt(|annual return| / max(turnover, 12.5%))."""
    import pandas as pd

    t = pd.to_datetime(unix_times, unit="s")
    years = t.year.to_numpy()
    ppy = infer_periods_per_year(unix_times)
    closed = [x for x in trades if not x.get("open")]
    tr_year = np.array([int(str(x["exit_time"])[:4]) for x in closed]) if closed else np.array([], dtype=int)
    rows = []
    for y in np.unique(years):
        idx = np.flatnonzero(years == y)
        start_eq = equity[idx[0] - 1] if idx[0] > 0 else initial_capital
        eq = np.concatenate(([start_eq], equity[idx]))
        rets = np.diff(eq) / initial_capital
        sd = rets.std(ddof=1) if len(rets) > 1 else 0.0
        sharpe = float(rets.mean() / sd * np.sqrt(ppy)) if sd > 0 else 0.0
        pnl = float(eq[-1] - eq[0])
        dd = float(np.max(np.maximum.accumulate(eq) - eq))
        yt = [x for x, ty in zip(closed, tr_year) if ty == y]
        notional = sum(x["qty"] * point_value * (abs(x["entry_price"]) + abs(x["exit_price"])) for x in yt)
        days = max(1, len(np.unique(t[idx].normalize())))
        turnover = notional / days / initial_capital
        annual_ret = pnl / initial_capital * (ppy / max(1, len(idx)))
        fitness = sharpe * np.sqrt(abs(annual_ret) / max(turnover, 0.125))
        rows.append({
            "year": str(y), "net_profit": round(pnl, 2), "sharpe": round(sharpe, 2),
            "returns_pct": round(pnl / initial_capital * 100, 2), "drawdown_pct": round(dd / initial_capital * 100, 2),
            "turnover_pct": round(turnover * 100, 4), "fitness": round(float(fitness), 2),
            "margin_bps": round(pnl / notional * 1e4, 2) if notional else None,
            "long_trades": sum(x["side"] == "BUY" for x in yt), "short_trades": sum(x["side"] == "SHORT" for x in yt),
        })
    return rows


def overall_fitness(sharpe: float, net_profit: float, n_bars: int, ppy: float, yearly: List[Dict[str, Any]],
                    initial_capital: float) -> Optional[float]:
    """Whole-test fitness with the same formula as the yearly rows (turnover averaged over years)."""
    if not yearly or n_bars < 2:
        return None
    annual_ret = net_profit / initial_capital * (ppy / n_bars)
    turnover = float(np.mean([y["turnover_pct"] for y in yearly])) / 100
    return round(float(sharpe * np.sqrt(abs(annual_ret) / max(turnover, 0.125))), 2)


# Thresholds for the pre-acceptance checklist (BRAIN "Check Submission" style). Edit to taste.
CHECKS = {"sharpe": 1.0, "fitness": 1.0, "trades": 30, "profit_factor": 1.1, "max_drawdown_pct": 30.0,
          "max_year_share_pct": 50.0, "positive_years_pct": 60.0,
          "max_turnover_pct_for_fitness": 200.0}


def submission_checks(metrics: Dict[str, Any], yearly: List[Dict[str, Any]], warnings: List[str]) -> List[Dict[str, Any]]:
    """PASS / FAIL / PENDING list that every result must clear before it is trusted."""
    c = CHECKS
    out = []

    def add(cid, label, ok, value, rule):
        out.append({"id": cid, "label": label, "status": "PENDING" if ok is None else "PASS" if ok else "FAIL",
                    "value": value, "rule": rule})

    pf = metrics.get("profit_factor")
    add("sharpe", "Sharpe ratio", metrics["sharpe_ratio"] >= c["sharpe"], metrics["sharpe_ratio"], f">= {c['sharpe']}")
    # The fitness formula assumes an unlevered book; leveraged intraday futures turn over many times the
    # capital per day and would always fail, which says nothing about the edge. Report it as not applicable.
    levered = any(y.get("turnover_pct", 0) > c["max_turnover_pct_for_fitness"] for y in yearly)
    add("fitness", "Fitness", None if metrics.get("fitness") is None or levered else metrics["fitness"] >= c["fitness"],
        metrics.get("fitness"), f">= {c['fitness']}" + (" (not applicable: turnover > "
                                                       f"{c['max_turnover_pct_for_fitness']:.0f}% of capital per day)"
                                                       if levered else ""))
    add("trades", "Closed trades", metrics["total_trades"] >= c["trades"], metrics["total_trades"], f">= {c['trades']}")
    add("profit_factor", "Profit factor", None if pf is None else pf >= c["profit_factor"], pf,
        f">= {c['profit_factor']} (no losing trade: not testable)")
    add("drawdown", "Max drawdown %", metrics["max_drawdown_pct"] <= c["max_drawdown_pct"], metrics["max_drawdown_pct"],
        f"<= {c['max_drawdown_pct']}%")
    add("costs", "Avg trade beats instrument cost threshold", metrics.get("avg_trade_threshold_pass"),
        metrics.get("avg_trade_threshold_pass"), "needs an instrument preset")
    gains = [y["net_profit"] for y in yearly if y["net_profit"] > 0]
    total = metrics["net_profit"]
    share = max(gains) / total * 100 if total > 0 and gains else None
    add("concentration", "Largest single-year share of total profit",
        False if total <= 0 or share is None else share <= c["max_year_share_pct"], None if share is None else round(share, 1),
        f"<= {c['max_year_share_pct']}% (fails when the total is not positive)")
    pos = sum(y["net_profit"] > 0 for y in yearly) / len(yearly) * 100 if yearly else 0.0
    add("positive_years", "Profitable years", pos >= c["positive_years_pct"], round(pos, 1), f">= {c['positive_years_pct']}%")
    add("lookahead", "No lookahead", not any(w.startswith("LOOKAHEAD") for w in warnings), None, "strategy is causal")
    add("execution", "Fills achievable, account solvent",
        not metrics.get("ruined_at") and not metrics.get("fill_order_violations"), None, "no ruin, no impossible fills")
    return out


def split_report(equity: np.ndarray, unix_times: np.ndarray, stamps, trades: List[Dict[str, Any]],
                 initial_capital: float, oos_pct: float) -> Optional[Dict[str, Any]]:
    """Same run, two segments: in-sample = first (100 - oos_pct)% of bars, out-of-sample = the rest.
    A trade belongs to the segment it was entered in. Equity numbers are measured inside each segment."""
    n = len(equity)
    s = n - int(round(n * oos_pct / 100.0))
    if not 0 < s < n:
        return None
    split_time = int(unix_times[s])
    closed = [t for t in trades if not t.get("open")]

    def segment(lo: int, hi: int, chosen: List[Dict[str, Any]]) -> Dict[str, Any]:
        start = equity[lo - 1] if lo > 0 else initial_capital
        eq = np.concatenate(([start], equity[lo:hi]))
        st = trade_stats(chosen, initial_capital)
        return {"bars": hi - lo, "from": str(stamps[lo]), "to": str(stamps[hi - 1]),
                "net_profit": round(float(eq[-1] - eq[0]), 2),
                "return_pct": round(float((eq[-1] - eq[0]) / start * 100.0), 2) if start > 0 else None,
                "max_drawdown": round(float(np.max(np.maximum.accumulate(eq) - eq)), 2),
                **{k: st.get(k) for k in ("total_trades", "win_rate_pct", "profit_factor", "avg_trade")}}

    return {"split_time": split_time, "split_at": str(stamps[s]), "oos_pct": oos_pct,
            "is": segment(0, s, [t for t in closed if t["entry_unix"] < split_time]),
            "oos": segment(s, n, [t for t in closed if t["entry_unix"] >= split_time])}


def extremes_index(equity: np.ndarray, dd: Optional[np.ndarray] = None, buckets: int = 3000) -> np.ndarray:
    """Bars to draw for the equity / drawdown curves: per bucket its first and last bar plus the bars of its highest
    and lowest equity and deepest drawdown. Every drawn point is a real bar, and no peak, trough or drawdown low is
    skipped (an evenly spaced sample can step over them)."""
    n = len(equity)
    if dd is None:
        peaks = np.maximum.accumulate(equity)
        dd = (equity - peaks) / np.where(peaks == 0, 1.0, peaks)
    if n <= buckets * 5:
        return np.arange(n)
    edges = np.linspace(0, n, buckets + 1).astype(int)
    keep = [edges[:-1], edges[1:] - 1]
    for f, arr in ((np.argmax, equity), (np.argmin, equity), (np.argmin, dd)):
        keep.append(np.array([lo + f(arr[lo:hi]) for lo, hi in zip(edges[:-1], edges[1:])]))
    return np.unique(np.concatenate(keep))


def daily_pnl(equity: np.ndarray, trade_day: np.ndarray, start: float) -> np.ndarray:
    """P&L of each trade day: end-of-day equity minus the previous day's (start = equity before the window)."""
    last = np.flatnonzero(np.append(np.diff(trade_day) != 0, True))
    return np.diff(np.concatenate(([start], equity[last])))


def pbo_cscv(pnl: np.ndarray, s: int = 16) -> Optional[Dict[str, Any]]:
    """Probability of Backtest Overfitting by combinatorially symmetric cross-validation (Bailey, Borwein,
    Lopez de Prado, Zhu). pnl: T periods x N trials. The T rows are cut into s equal blocks; for every way of
    taking half the blocks as in-sample, the trial with the best in-sample Sharpe is located in the
    out-of-sample ranking: w = rank / (N + 1), logit = ln(w / (1 - w)). PBO = share of logits <= 0, i.e. how
    often the in-sample winner is at or below the out-of-sample median."""
    from itertools import combinations
    t, n = pnl.shape
    s = min(s, (t // 2) // 2 * 2)  # even, at least 2 rows per block
    if n < 2 or s < 4:
        return None
    blocks = np.array_split(np.arange(t - t % s), s)
    sums = np.array([pnl[b].sum(axis=0) for b in blocks])          # s x n
    sq = np.array([(pnl[b] ** 2).sum(axis=0) for b in blocks])
    k = len(blocks[0]) * (s // 2)                                   # rows in each half
    combos = np.array(list(combinations(range(s), s // 2)))
    pick = np.zeros((len(combos), s))
    pick[np.arange(len(combos))[:, None], combos] = 1.0             # splits x blocks, 1 = in-sample block

    def sharpe(sm, sqm):
        mean = sm / k
        sd = np.sqrt(np.maximum(sqm / k - mean ** 2, 0.0))
        return np.where(sd > 1e-12, mean / np.where(sd > 1e-12, sd, 1.0), 0.0)

    logits = []
    for lo in range(0, len(pick), 512):  # chunks keep memory at 512 x n
        p = pick[lo:lo + 512]
        is_sum, is_sq = p @ sums, p @ sq
        is_sr = sharpe(is_sum, is_sq)
        oos_sr = sharpe(sums.sum(axis=0) - is_sum, sq.sum(axis=0) - is_sq)
        best = np.argmax(is_sr, axis=1)
        v = oos_sr[np.arange(len(p)), best][:, None]
        rank = (oos_sr < v).sum(axis=1) + ((oos_sr == v).sum(axis=1) + 1) / 2.0  # average rank, 1..N
        w = rank / (n + 1.0)
        logits.append(np.log(w / (1.0 - w)))
    logits = np.concatenate(logits)
    return {"pbo": float(np.mean(logits <= 0)), "splits": len(logits), "blocks": s, "trials": n,
            "median_logit": float(np.median(logits))}


def trade_days_per_year(trade_day: np.ndarray, unix_times: np.ndarray) -> float:
    """Trade days actually observed per calendar year (~252 CME futures, ~365 crypto)."""
    days = len(np.unique(trade_day))
    elapsed = float(unix_times[-1] - unix_times[0]) if len(unix_times) > 1 else 0.0
    return (days - 1) * SECONDS_PER_YEAR / elapsed if elapsed > 0 and days > 1 else 252.0


def effective_trials(pnl: np.ndarray, total: int, sims: int = 4000, seed: int = 0,
                     days_per_year: float = 252.0) -> Optional[Dict[str, Any]]:
    """How many independent trials the search is worth, from the correlation matrix C of the trials' daily P&L.
    With no edge, each trial's Sharpe estimate is about N(0, 1/T) and the estimates are correlated like the P&L, so
    the expected best Sharpe is E[max Z] / sqrt(T) with Z ~ N(0, C). Z is drawn through the eigen-decomposition
    C = Q diag(lambda) Q': Z = Q (sqrt(lambda) * e), e standard Normal. n_eff is the number of independent trials
    with that same expected maximum.
    Simulation check (test_optimize_math.py): this matches the realized best Sharpe of correlated noise within a
    few percent for clustered, equally correlated and grid-like trials. The interpolation N = rho + (1 - rho) M with
    the average correlation rho (Bailey & Lopez de Prado 2014, appendix) is off by up to 40% either way there, and
    the participation ratio (sum lambda)^2 / sum lambda^2 undercounts badly.
    total: trials in the whole search. When pnl holds only a sample of them, n_eff is scaled by total / sampled,
    an upper bound (more cells of the same grid add fewer and fewer independent ones).
    Trials that never traded cannot be the best and are left out of C."""
    t, sampled = pnl.shape
    live = pnl[:, pnl.std(axis=0) > 0]
    m = live.shape[1]
    if m < 2 or t < 3:
        return None
    c = np.corrcoef(live, rowvar=False)
    rho = min(max(float((c.sum() - m) / (m * (m - 1))), 0.0), 1.0)
    lam, q = np.linalg.eigh(c)
    root = np.sqrt(np.maximum(lam, 0.0))
    rng = np.random.default_rng(seed)
    best = 0.0
    for part in np.array_split(np.arange(sims), max(1, sims * m // 2_000_000)):  # bounded memory
        best += float(((rng.standard_normal((len(part), m)) * root) @ q.T).max(axis=1).sum())
    best /= sims
    lo, hi = 1.0, float(max(m, 2))
    if expected_max_normal(hi) <= best:
        n_eff = hi
    else:
        for _ in range(60):  # expected_max_normal is increasing: bisect
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if expected_max_normal(mid) < best else (lo, mid)
        n_eff = 0.5 * (lo + hi)
    n_eff = max(1.0, n_eff * max(1.0, total / sampled))
    sr0 = expected_max_normal(n_eff) / math.sqrt(t)
    return {"rho": rho, "n_eff": n_eff, "n_total": total, "sr0_day": sr0, "sr0_ann": sr0 * math.sqrt(days_per_year),
            "sampled": sampled}


def stationary_bootstrap_counts(t: int, reps: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap: reps x t matrix of how often each period is drawn.
    Blocks start at uniform random periods, have geometric lengths with mean `block`, and wrap around."""
    p = 1.0 / block
    new = rng.random((reps, t)) < p
    new[:, 0] = True
    starts = rng.integers(0, t, size=(reps, t))
    pos = np.arange(t)
    # index of the start of the block each draw belongs to
    seg_start = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    idx = (np.take_along_axis(starts, seg_start, axis=1) + (pos - seg_start)) % t
    counts = np.zeros((reps, t))
    np.add.at(counts, (np.repeat(np.arange(reps), t), idx.ravel()), 1.0)
    return counts


def spa_test(diff: np.ndarray, reps: int = 1000, block: Optional[float] = None, seed: int = 0) -> Optional[Dict[str, Any]]:
    """Hansen (2005) Superior Predictive Ability test (studentized, consistent p-value) and White (2000) Reality
    Check (not studentized), with a stationary bootstrap (Politis & Romano 1994).
    SPA statistic: max(0, max_k sqrt(T) dbar_k / s_k), s_k the model's standard deviation. Dividing by each model's
    own deviation stops a few wild, edgeless models from setting the bar for a steady one.
    Measured on noise (500 runs, T = 300, 20 models): rejects 6% at the 5% level for independent days, 3% with fat
    tails, about 10% when days are autocorrelated at 0.3 (the Reality Check does the same there).
    diff: T periods x K models of (model P&L - benchmark P&L), higher = better.
    H0: no model beats the benchmark in expectation. Small p-values mean the best model's edge over the
    benchmark survives the search over all K models.
    - SPA consistent: bootstrap means are recentred only for models within sqrt(2 log log T) standard errors
      below the benchmark, so many poor models do not dilute the test.
    - Reality Check: every model recentred (the conservative upper bound)."""
    d = np.asarray(diff, dtype=float)
    t, k = d.shape
    if t < 10 or k < 1:
        return None
    block = block or max(1.0, round(t ** (1.0 / 3.0)))
    rng = np.random.default_rng(seed)
    counts = stationary_bootstrap_counts(t, reps, block, rng)
    dbar = d.mean(axis=0)
    boot = counts @ d / t                                   # reps x k bootstrap means
    sd = d.std(axis=0)
    live = sd > 0                                           # a model identical to the benchmark has nothing to test
    if not live.any():
        return None
    x, m, bm = d[:, live], dbar[live], boot[:, live]
    tstat = m / sd[live] * math.sqrt(t)
    # bootstrap-t: every replicate is divided by its own deviation, so the reference distribution carries the
    # uncertainty of the standard error too (a fixed one made the test reject pure noise 9% of the time, not 5%)
    bsd = np.sqrt(np.maximum(counts @ (x * x) / t - bm * bm, 1e-300))
    valid = tstat >= -math.sqrt(2.0 * math.log(math.log(t)))
    stat = max(0.0, float(tstat.max()))
    tb = (bm - np.where(valid, m, 0.0)) / bsd * math.sqrt(t)
    p_spa = float(np.mean(np.maximum(tb.max(axis=1), 0.0) > stat))
    p_rc = float(np.mean(np.max(boot - dbar, axis=1) > float(np.max(dbar))))
    return {"p_spa": p_spa, "p_rc": p_rc, "best": int(np.argmax(dbar)), "best_t": int(np.flatnonzero(live)[np.argmax(tstat)]),
            "t_best": round(float(tstat.max()), 3), "models": k, "periods": t, "block": block, "reps": reps}


def ras_sharpe(pnl: np.ndarray, delta: float = 0.05, sims: int = 2000, seed: int = 0,
               periods_per_year: float = 252.0) -> Optional[Dict[str, Any]]:
    """Rademacher Anti-Serum (Paleologo 2024) lower bound on the Sharpe ratio of the best of N candidates.
    pnl: T periods x N candidates. Each column is scaled to unit RMS (column norm sqrt(T)); then with
    probability >= 1 - delta, for every candidate n:
        theta_n >= theta_hat_n - 2 R_hat - 3 sqrt(2 log(2/delta) / T) - sqrt(2 log(2N/delta) / T)
    R_hat = E[max_n (1/T) sum_t eps_t X_tn] over random signs eps: the class's capacity to fit noise, which is
    small when the candidates are highly correlated (a parameter grid) and large when they are independent."""
    x = np.asarray(pnl, dtype=float)
    rms = np.sqrt((x * x).mean(axis=0)) if x.ndim == 2 else None
    if rms is None or x.shape[0] < 10:
        return None
    keep = rms > 0
    x = x[:, keep] / rms[keep]
    t, n = x.shape
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    r_hat = 0.0
    for chunk in np.array_split(np.arange(sims), max(1, sims // 250)):  # bounded memory
        eps = rng.choice((-1.0, 1.0), size=(len(chunk), t))
        r_hat += float((eps @ x / t).max(axis=1).sum())
    r_hat /= sims
    theta = x.mean(axis=0)
    err = 3 * math.sqrt(2 * math.log(2 / delta) / t) + math.sqrt(2 * math.log(2 * n / delta) / t)
    best = int(np.argmax(theta))
    ann = math.sqrt(periods_per_year)
    # theta = mean / RMS per period; Sharpe = mean / std = theta / sqrt(1 - theta^2) (monotone, so the bound holds)
    to_sr = lambda th: th / math.sqrt(max(1e-12, 1.0 - th * th)) if abs(th) < 1 else math.copysign(1e6, th)
    return {"best": int(np.flatnonzero(keep)[best]), "candidates": n, "periods": t, "delta": delta,
            "rademacher": round(r_hat, 6), "estimation_error": round(err, 6),
            "best_sharpe_ann": round(to_sr(float(theta[best])) * ann, 4),
            "lower_bound_ann": round(to_sr(float(theta[best] - 2 * r_hat - err)) * ann, 4),
            "positive_candidates": int(np.sum(theta - 2 * r_hat - err > 0))}
