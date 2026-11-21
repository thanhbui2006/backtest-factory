"""Audit: explicit fill() execution must agree with the array path and respect Properties."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import Signals


def _df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    open_ = np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 0.3, n)
    high = np.maximum(open_, close) + rng.uniform(0, 1, n)
    low = np.minimum(open_, close) - rng.uniform(0, 1, n)
    ts = pd.date_range("2024-01-01", periods=n, freq="5min")
    return pd.DataFrame({"timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                         "open": open_, "high": high, "low": low, "close": close, "volume": 1.0})


def _as_fills(df, signals, on_close):
    """The same strategy expressed with fill(): change at bar i -> next open (or this close)."""
    out = np.zeros(len(df)).view(Signals)
    fills, prev = [], 0
    for i, s in enumerate(signals):
        if s != prev:
            if on_close:
                fills.append((i, int(s), float(df["close"].iloc[i]), ""))
            elif i + 1 < len(df):
                fills.append((i + 1, int(s), float(df["open"].iloc[i + 1]), ""))
            prev = s
    out.fills = fills
    return out


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("on_close", [False, True])
def test_fills_match_array_execution(seed, on_close):
    df = _df(seed=seed)
    rng = np.random.default_rng(seed)
    signals = np.repeat(rng.integers(-1, 2, len(df) // 10 + 1), 10)[:len(df)].astype(float)
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=2, point_value=5,
                         commission_type="cash_per_contract", commission_value=1.5, slippage_type="ticks",
                         slippage_value=1, tick_size=0.25, direction="long_short", process_orders_on_close=on_close)
    a = StrategyEngine(s).run(df, signals)
    b = StrategyEngine(s).run(df, _as_fills(df, signals, on_close))
    key = lambda t: (t["side"], t["entry_time"], t["entry_price"], t["exit_time"], t["exit_price"], t["pnl"])
    assert [key(t) for t in a["trades"]] == [key(t) for t in b["trades"]]
    np.testing.assert_allclose(a["equity"], b["equity"])


def test_fills_respect_direction():
    df = _df(50)
    sig = np.zeros(len(df)).view(Signals)
    sig.fills = [(5, -1, float(df["close"].iloc[5]), ""), (10, 0, float(df["close"].iloc[10]), "")]
    out = StrategyEngine(StrategySettings(direction="long_only")).run(df, sig)
    assert out["trades"] == []


@pytest.mark.parametrize("seed", range(3))
def test_exits_equal_properties_points(seed):
    df = _df(seed=seed)
    rng = np.random.default_rng(seed)
    raw = np.repeat(rng.integers(-1, 2, len(df) // 20 + 1), 20)[:len(df)].astype(float)
    s = dict(initial_capital=1e6, order_size_type="fixed", order_size=1, tick_size=0.25, direction="long_short",
             commission_value=0, slippage_value=0)
    a = StrategyEngine(StrategySettings(**s, stop_basis="points", stop_loss_pct=2, take_profit_pct=3)).run(df, raw)
    sig = raw.copy().view(Signals)
    sig.exits = {"long_stop": 2.0, "long_target": 3.0, "short_stop": 2.0, "short_target": 3.0}
    b = StrategyEngine(StrategySettings(**s)).run(df, sig)
    assert sum(t["exit_reason"] in ("SL", "TP") for t in a["trades"]) > 5
    assert [(t["exit_reason"], t["exit_price"]) for t in a["trades"]] == [(t["exit_reason"], t["exit_price"]) for t in b["trades"]]


def test_fill_entry_inside_bar_does_not_book_that_bars_extremes_as_drawdown():
    df = _df(5)
    df.loc[2, ["open", "high", "low", "close"]] = [100, 100, 50, 100]  # deep wick before a close entry
    sig = np.zeros(5).view(Signals)
    sig.fills = [(2, 1, 100.0, "")]
    s = StrategySettings(initial_capital=10000, order_size_type="fixed", order_size=1, commission_value=0,
                         slippage_value=0)
    out = StrategyEngine(s).run(df, sig)
    assert out["equity_low"][2] == pytest.approx(out["equity"][2])


def test_warns_when_code_overrides_properties_exits():
    from fastapi.testclient import TestClient
    from backend.app.main import app
    from backend.app.data.loader import list_data_files
    f = list_data_files()[0]["filename"]
    code = "def generate_signals(df):\n    exits(stop=5)\n    return np.ones(len(df))"
    r = TestClient(app).post("/api/backtest/run", json={"filename": f, "strategy_code": code, "stop_loss_pct": 1.0,
                                                       "end_date": None})
    assert r.status_code == 200
    assert any("Properties" in w and "exits()" in w for w in r.json()["warnings"])


# ---- 1. windows (walk-forward / holdout) start flat in both execution modes
@pytest.mark.parametrize("seed", range(3))
def test_window_starts_flat_and_modes_agree(seed):
    from backend.app.core.strategy_runner import slice_signals
    df = _df(seed=seed)
    rng = np.random.default_rng(seed)
    signals = np.repeat(rng.integers(-1, 2, len(df) // 10 + 1), 10)[:len(df)].astype(float)
    start = 155  # mid-block: a position is already open here
    while signals[start - 1] == 0:
        start += 1
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, commission_value=0,
                         slippage_value=0, direction="long_short", process_orders_on_close=True)
    win = df.iloc[start:].reset_index(drop=True)
    a = StrategyEngine(s).run(win, slice_signals(signals.view(Signals), start, len(df)))
    b = StrategyEngine(s).run(win, slice_signals(_as_fills(df, signals, True), start, len(df)))
    first_change = next(k for k in range(start, len(df)) if signals[k] != signals[start - 1])
    assert all(t["entry_unix"] >= df["unix_time"].iloc[first_change] for t in a["trades"])  # no carried entry
    key = lambda t: (t["side"], t["entry_time"], t["exit_time"], t["pnl"])
    assert [key(t) for t in a["trades"]] == [key(t) for t in b["trades"]]


# ---- 2. fill order inside a bar is checked against the finer price path
def test_fill_order_impossible_on_intrabar_path_is_flagged():
    df = _df(3)
    df.loc[1, ["open", "high", "low", "close"]] = [100, 110, 90, 100]
    # finer path for bar 1: up to 110 first, then down to 90, then close 100
    prices = np.array([df["close"][0], 100, 110, 90, 100, df["close"][2]], dtype=float)
    offsets = np.array([0, 1, 5, 6])
    sig = np.zeros(3).view(Signals)
    sig.fills = [(1, 1, 90.0, ""), (1, 0, 110.0, "")]  # buy the low, then sell the high: 110 came first
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, commission_value=0, slippage_value=0)
    bad = StrategyEngine(s).run(df, sig, (prices, offsets))
    assert bad["metrics"]["fill_order_violations"] == 1
    sig.fills = [(1, 1, 110.0, ""), (1, 0, 90.0, "")]  # sell side order that did happen: 110 then 90
    ok = StrategyEngine(s).run(df, sig, (prices, offsets))
    assert ok["metrics"]["fill_order_violations"] == 0
