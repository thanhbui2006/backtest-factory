"""Regression tests for the full audit (Monte Carlo, optimizer, analytics, metrics)."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core import analytics_stats as S
from backend.app.core.analytics import tear_sheet
from backend.app.core.strategy_engine import StrategySettings


# ---------------------------------------------------------------- Monte Carlo
def _base(pnls, key="pnl"):
    return {"trades": [{"open": False, "pnl": p, "return_on_equity_pct": p} for p in pnls]}


def test_trade_resampling_account_cannot_trade_after_it_is_wiped_out():
    """Equity <= 0 is absorbing: the engine stops entering after ruin, so a simulated path must not recover."""
    from backend.app.core.monte_carlo import _trade_resampling
    s = StrategySettings(initial_capital=100.0, order_size_type="fixed")
    # shuffle of [-150, +200]: order (-150, +200) dips to -50 first -> wiped; order (+200, -150) survives at 150
    out = _trade_resampling(_base([-150.0, 200.0]), s, "trade_shuffle", 400, np.random.default_rng(0), 50.0)
    assert 20 < out["prob_loss_pct"] < 80          # the wiped paths end at -100%, not at +50%
    assert out["total_return_pct"]["p5"] == -100.0 and out["total_return_pct"]["p95"] == 50.0
    assert out["max_drawdown_pct"]["p95"] == 100.0  # capped: nothing below zero equity


def test_trade_resampling_compounding_loss_over_100pct_is_ruin_not_a_sign_flip():
    from backend.app.core.monte_carlo import _trade_resampling
    s = StrategySettings(initial_capital=100.0, order_size_type="percent_of_equity")
    out = _trade_resampling(_base([-150.0, -150.0, 10.0]), s, "trade_bootstrap", 300, np.random.default_rng(1), 50.0)
    assert out["total_return_pct"]["p5"] >= -100.0 and out["total_return_pct"]["p95"] <= 34.0  # 1.1^3 - 1 max


def test_sequential_simulations_do_not_share_global_state():
    """Two requests running at once must not read each other's data (the sequential path used a module global)."""
    from backend.app.core import monte_carlo as mc
    import inspect
    src = inspect.getsource(mc._synthetic_markets)
    assert "_MC.update" not in src


# ---------------------------------------------------------------- optimizer
def test_grid_has_no_duplicate_combinations_for_integer_parameters():
    from backend.app.core.optimizer import build_grid
    combos = build_grid({"n": {"start": 1, "stop": 3, "step": 0.5}}, {"n": 2})
    assert [c["n"] for c in combos] == [1, 2, 3]


def test_wfe_annualises_each_window_by_its_real_length():
    from backend.app.core.optimizer import WalkForwardConfig, _summarize
    m = lambda net, final: {"net_profit": net, "profit_factor": 2.0, "total_trades": 40, "max_drawdown_pct": 5.0,
                            "final_capital": final, "sharpe_ratio": 1.0}
    runs = [  # IS: +10% over 365 days. OOS 1: +2.5% over 91 days. OOS 2 (stub): +1.25% over 45 days (same daily rate)
        {"run": 1, "is_start": "2020-01-01", "is_end": "2020-12-31", "oos_end": "2021-04-01", "oos_start_capital": 1000.0,
         "best": {"params": {"n": 1}, "metrics": m(100.0, 1100.0)}, "oos": {"metrics": m(25.0, 1025.0)}},
        {"run": 2, "is_start": "2020-04-01", "is_end": "2021-04-01", "oos_end": "2021-05-16", "oos_start_capital": 1000.0,
         "best": {"params": {"n": 1}, "metrics": m(100.0, 1100.0)}, "oos": {"metrics": m(12.5, 1012.5)}},
    ]
    out = _summarize(runs, WalkForwardConfig(is_days=365, oos_days=91), 1000.0, 1)
    assert out["wfe_pct"] == pytest.approx(100.0, abs=1.5)  # same daily rate in and out of sample


# ---------------------------------------------------------------- analytics
def _days(n, start="2022-01-03"):
    return [int(d.strftime("%Y%m%d")) for d in pd.bdate_range(start, periods=n)]


def test_drawdown_counts_a_loss_on_the_first_day():
    eq = np.r_[90_000.0, np.full(9, 95_000.0)]            # day 1 loses 10% of the 100k start
    a = tear_sheet(_days(10), eq, np.linspace(100, 101, 10), [], 100_000)
    assert a["drawdown"][0] == pytest.approx(-0.10)
    assert a["drawdown_metrics"]["max_dd"] == pytest.approx(-0.10)
    assert a["time_underwater"]["days"][0] == 1 and a["time_underwater"]["current"] == 10


def test_benchmark_matches_the_buy_and_hold_kpi_when_the_first_bar_is_given():
    close = np.linspace(102, 110, 10)                     # day closes; the first bar of the data closed at 100
    eq = np.linspace(100_500, 105_000, 10)
    a = tear_sheet(_days(10), eq, close, [], 100_000, bench_start=100.0)
    assert a["benchmark_wealth"][0] == pytest.approx(1.02) and a["benchmark_wealth"][-1] == pytest.approx(1.10)


def test_open_trades_are_not_counted_as_closed():
    tr = [{"pnl": 10.0, "commission": 1.0, "entry_unix": 0, "exit_unix": 60, "qty": 1, "entry_price": 1.0, "open": False},
          {"pnl": -99.0, "commission": 0.0, "entry_unix": 100, "exit_unix": 160, "qty": 1, "entry_price": 1.0, "open": True}]
    a = tear_sheet(_days(10), np.linspace(100_100, 101_000, 10), np.linspace(100, 101, 10), tr, 100_000)
    assert a["trades"]["n"] == 1 and a["win_ci"]["n"] == 1 and a["win_ci"]["k"] == 1


def test_horizon_mean_and_ci_use_the_same_windows():
    rng = np.random.default_rng(5)
    r = rng.normal(0.001, 0.01, 400)
    eq = 100_000 * np.cumprod(1 + r)
    a = tear_sheet(_days(400), eq, np.linspace(100, 120, 400), [], 100_000)
    h1 = next(h for h in a["horizons"] if h["days"] == 1)
    assert h1["mean"] == pytest.approx(r.mean(), rel=1e-5)   # every day counted, including the first


def test_episode_time_under_water_from_the_start():
    w = np.array([0.95, 0.97, 1.01, 1.02])
    e = S.episode_quantiles(w, ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], q=1.0)
    assert e["episodes"] == 1 and e["dd_q"] == pytest.approx(0.05) and e["tuw_q_days"] == 2


# ---------------------------------------------------------------- metrics
def test_max_drawdown_measures_from_the_starting_capital():
    from backend.app.core.metrics import calculate_report
    eq = np.array([90.0, 95.0, 96.0])                     # first bar already 10 below the 100 start
    t = np.arange(3) * 86400
    r = calculate_report(eq, [], [], np.array([1.0, 1.0, 1.0]), t, 100.0, 0.0, 0.0)
    assert r["max_drawdown"] == 10.0 and r["max_drawdown_pct"] == 10.0


# ---------------------------------------------------------------- vectorised rolling == per-window reference
def test_vectorised_rolling_regression_equals_per_window_ols_nw():
    rng = np.random.default_rng(21)
    n, w = 420, 60
    idx = pd.bdate_range("2021-01-04", periods=n)
    x = rng.normal(0, 0.01, n)
    e = np.convolve(rng.normal(0, 0.008, n + 2), [1, 0.4, 0.2], "valid")
    y = 0.0003 + 0.6 * x + e
    out = S.regression_summary(pd.Series(y, idx), pd.Series(x, idx), 252, w)
    L = S.nw_lag(w)
    for i in (w - 1, 200, n - 1):
        ref = S.ols_nw(y[i - w + 1:i + 1], x[i - w + 1:i + 1], L)
        assert out["rolling_beta_lo"][i] == pytest.approx(ref["beta"] - 1.96 * ref["se_beta"], rel=1e-6)
        assert out["rolling_beta_hi"][i] == pytest.approx(ref["beta"] + 1.96 * ref["se_beta"], rel=1e-6)
        assert out["rolling_alpha_t"][i] == pytest.approx(ref["t_alpha"], rel=1e-6)
    assert out["rolling_beta_lo"][w - 2] is None


def test_vectorised_rolling_drawdown_and_cvar_equal_the_loop():
    from backend.app.core.analytics import rolling_stats
    rng = np.random.default_rng(22)
    n, w = 300, 40
    idx = pd.bdate_range("2021-01-04", periods=n)
    r = pd.Series(rng.normal(0.0003, 0.012, n), idx)
    out = rolling_stats(r, r * 0.5, w, 252)
    for i in (w - 1, 150, n - 1):
        win = r.to_numpy()[i - w + 1:i + 1]
        wl = np.cumprod(1 + win)
        assert out["max_dd"][i] == pytest.approx((wl / np.maximum.accumulate(np.maximum(wl, 1.0)) - 1).min(), rel=1e-6, abs=1e-12)
        q = np.quantile(win, 0.05)
        assert out["cvar95"][i] == pytest.approx(win[win <= q].mean(), rel=1e-6)
    assert out["max_dd"][w - 2] is None and out["cvar95"][w - 2] is None
