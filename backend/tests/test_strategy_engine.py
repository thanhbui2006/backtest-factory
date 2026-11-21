import numpy as np
import pandas as pd
import pytest

from backend.app.core.metrics import probabilistic_sharpe
from backend.app.core.monte_carlo import METHODS, run_monte_carlo, synthetic_closes
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.core.templates import DEFAULT_STRATEGY_CODE, RSI_STRATEGY_CODE
from backend.app.data.loader import list_data_files, load_dataset

FREE = dict(commission_value=0.0, slippage_value=0.0)


def make_df(opens, highs=None, lows=None, closes=None):
    opens = np.asarray(opens, dtype=float)
    closes = opens if closes is None else np.asarray(closes, dtype=float)
    highs = np.maximum(opens, closes) if highs is None else np.asarray(highs, dtype=float)
    lows = np.minimum(opens, closes) if lows is None else np.asarray(lows, dtype=float)
    ts = pd.date_range("2024-01-01", periods=len(opens), freq="h")
    return pd.DataFrame({
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "unix_time": (((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1))).astype(int),
        "open": opens, "high": highs, "low": lows, "close": closes, "volume": 1.0,
    })


def closed(result):
    return [t for t in result["trades"] if not t["open"]]


def test_list_and_load_dataset():
    assert "BTC_USDT_1h.csv" in [f["filename"] for f in list_data_files()]
    df = load_dataset("BTC_USDT_1h.csv")
    assert {"open", "close", "unix_time"} <= set(df.columns)


def test_next_bar_open_fills_without_costs():
    df = make_df(np.arange(100, 130))
    signals = np.zeros(len(df))
    signals[10:20] = 1.0
    res = StrategyEngine(StrategySettings(**FREE)).run(df, signals)
    (t,) = closed(res)
    assert t["entry_price"] == 111 and t["exit_price"] == 121  # signal at bar t fills at open t+1
    assert t["pnl"] == pytest.approx(10000 / 111 * 10, abs=0.01)
    assert res["metrics"]["final_capital"] == pytest.approx(10000 + t["pnl"], abs=0.01)


def test_process_orders_on_close_and_percent_commission():
    df = make_df(np.full(30, 100.0))
    signals = np.zeros(len(df))
    signals[5:8] = 1.0
    s = StrategySettings(process_orders_on_close=True, commission_value=0.1, slippage_value=0.0)
    res = StrategyEngine(s).run(df, signals)
    (t,) = closed(res)
    assert t["entry_time"] == df["timestamp"][5] and t["exit_time"] == df["timestamp"][8]
    assert t["commission"] == pytest.approx(20.0)  # 0.1% of 10,000 on entry and exit
    assert res["metrics"]["final_capital"] == pytest.approx(9980.0)


def test_cash_per_contract_and_tick_slippage():
    df = make_df(np.full(10, 50.0))
    signals = np.zeros(len(df))
    signals[2:4] = 1.0
    s = StrategySettings(order_size_type="fixed", order_size=3, commission_type="cash_per_contract",
                         commission_value=1.5, slippage_type="ticks", slippage_value=2, tick_size=0.5)
    (t,) = closed(StrategyEngine(s).run(df, signals))
    assert t["entry_price"] == 51.0 and t["exit_price"] == 49.0
    assert t["commission"] == pytest.approx(9.0)
    assert t["pnl"] == pytest.approx(3 * -2.0 - 9.0)


def test_stop_loss_fills_at_stop_with_slippage_and_locks_reentry():
    opens = [100, 100, 100, 100, 95, 95, 95]
    lows = [100, 100, 100, 89, 95, 95, 95]
    df = make_df(opens, lows=lows, closes=opens)
    signals = np.array([1, 1, 1, 1, 1, 1, 1], dtype=float)
    s = StrategySettings(stop_loss_pct=10, commission_value=0.0, slippage_value=0.1)
    res = StrategyEngine(s).run(df, signals)
    trades = closed(res)
    assert len(trades) == 1 and not [t for t in res["trades"] if t["open"]]  # no re-entry while signal stays 1
    t = trades[0]
    assert t["exit_reason"] == "SL"
    assert t["exit_price"] == pytest.approx(90.0 * 0.999 * 1.001, rel=1e-3)
    assert t["mae_pct"] <= -10.0


def test_take_profit_is_a_limit_fill_and_gap_through_stop_fills_at_open():
    df = make_df([100, 100, 100, 112], highs=[100, 100, 106, 112], closes=[100, 100, 104, 112])
    sig = np.ones(4)
    (tp,) = closed(StrategyEngine(StrategySettings(take_profit_pct=5, **FREE)).run(df, sig))
    assert (tp["exit_reason"], tp["exit_price"]) == ("TP", 105.0)

    gap = make_df([100, 100, 80, 80])
    (sl,) = closed(StrategyEngine(StrategySettings(stop_loss_pct=5, **FREE)).run(gap, np.ones(4)))
    assert (sl["exit_reason"], sl["exit_price"]) == ("SL", 80.0)


def test_trailing_stop_follows_high_water():
    df = make_df([100, 100, 120, 120], highs=[100, 100, 130, 120], lows=[100, 100, 100, 100],
                 closes=[100, 100, 120, 120])
    (t,) = closed(StrategyEngine(StrategySettings(trailing_stop_pct=10, **FREE)).run(df, np.ones(4)))
    # Bar 2 opens 120, nearer extreme is the high (130), then falls: trail = 130 * 0.9 = 117.
    assert (t["exit_reason"], t["exit_price"]) == ("Trail", 117.0)


def test_pyramiding_and_reversal():
    df = make_df(np.full(12, 10.0))
    signals = np.array([1, 2, 2, -1, -1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    s = StrategySettings(pyramiding=2, direction="long_short", order_size_type="fixed", order_size=1, **FREE)
    res = StrategyEngine(s).run(df, signals)
    sides = [t["side"] for t in closed(res)]
    assert sides == ["BUY", "BUY", "SHORT"]
    assert res["metrics"]["max_contracts_held"] == 2


def test_long_only_ignores_short_signals():
    df = make_df(np.arange(100, 120))
    res = StrategyEngine(StrategySettings(**FREE)).run(df, -np.ones(len(df)))
    assert res["trades"] == []


def test_report_contains_tradingview_fields():
    df = load_dataset("BTC_USDT_1h.csv")
    fn, error = compile_strategy(DEFAULT_STRATEGY_CODE)
    assert error is None
    m = StrategyEngine().run(df, fn(df.copy()))["metrics"]
    for key in ("net_profit", "gross_profit", "gross_loss", "max_runup", "max_drawdown", "sharpe_ratio",
                "sortino_ratio", "profit_factor", "psr_pct", "kelly_pct", "avg_mae_pct", "avg_mfe_pct",
                "max_consecutive_losses", "commission_paid", "by_side"):
        assert key in m
    assert 0.0 <= m["psr_pct"] <= 100.0
    assert m["periods_per_year"] == pytest.approx(8766, rel=0.01)


def test_psr_matches_known_cases():
    rng = np.random.default_rng(0)
    assert probabilistic_sharpe(rng.normal(0.01, 0.01, 1000)) > 0.99
    assert probabilistic_sharpe(rng.normal(-0.01, 0.01, 1000)) < 0.01


def test_strategy_runner_errors():
    _, error = compile_strategy("def generate_signals(df): invalid python syntax")
    assert error is not None
    _, error = compile_strategy(RSI_STRATEGY_CODE)
    assert error is None


@pytest.mark.parametrize("method", ["random_walk", "normal_random_walk", "brownian", "gbm", "block_bootstrap"])
def test_synthetic_paths_keep_shape(method):
    closes = load_dataset("BTC_USDT_1h.csv")["close"].to_numpy()
    path = synthetic_closes(method, closes, np.random.default_rng(1))
    assert len(path) == len(closes) and path[0] == closes[0] and np.all(path > 0)


def test_gbm_calibration_matches_real_volatility():
    closes = load_dataset("BTC_USDT_1h.csv")["close"].to_numpy()
    real_sigma = np.diff(np.log(closes)).std()
    rng = np.random.default_rng(7)
    sigmas = [np.diff(np.log(synthetic_closes("gbm", closes, rng))).std() for _ in range(20)]
    assert np.mean(sigmas) == pytest.approx(real_sigma, rel=0.05)


@pytest.mark.parametrize("method", METHODS)
def test_monte_carlo_methods(method):
    df = load_dataset("BTC_USDT_1h.csv")
    signal_fn, _ = compile_strategy(DEFAULT_STRATEGY_CODE)
    res = run_monte_carlo(df, signal_fn, StrategySettings(), method=method, n_sims=20, seed=3)
    assert res["n_sims"] == 20
    assert res["total_return_pct"]["p5"] <= res["total_return_pct"]["p95"]
    assert len(res["fan"]["real"]) == len(res["fan"]["x"])
    if method == "trade_shuffle":
        # Shuffling the order of trades never changes the final sum.
        assert res["total_return_pct"]["p5"] == res["total_return_pct"]["p95"]
    if method not in ("trade_shuffle", "trade_bootstrap"):
        assert 0.0 < res["p_value"] <= 1.0
