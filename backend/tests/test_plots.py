import pytest
import numpy as np
import pandas as pd

from backend.app.main import chart_payload
from backend.app.core.strategy_runner import compile_strategy

CODE = '''
def generate_signals(df, length=3):
    ema = df["close"].ewm(span=length, adjust=False).mean()
    vwap = (df["close"] * df["volume"]).cumsum() / df["volume"].cumsum()
    plot("EMA", ema)
    plot("VWAP", vwap)
    plot("vol", df["volume"], pane="lower")
    return np.where(df["close"] > ema, 1.0, 0.0)
'''


def _df(n=10):
    dt = pd.date_range("2024-01-02", periods=n, freq="1min")
    close = np.arange(1.0, n + 1)
    return pd.DataFrame({"dt": dt, "unix_time": ((dt - pd.Timestamp(0)) // pd.Timedelta(seconds=1)), "open": close, "high": close,
                         "low": close, "close": close, "volume": np.arange(1.0, n + 1) * 10})


def test_plot_values_match_independent_formula():
    fn, err = compile_strategy(CODE)
    assert err is None
    df = _df()
    fn(df)
    vwap = (df.close * df.volume).cumsum() / df.volume.cumsum()
    np.testing.assert_allclose(fn.plots["VWAP"]["values"], vwap)
    payload = chart_payload(df, np.ones(len(df)), [], fn.plots)
    by = {p["name"]: p for p in payload["plots"]}
    assert by["vol"]["pane"] == "lower" and [pt["value"] for pt in by["vol"]["points"]] == list(df.volume)
    assert by["EMA"]["points"][0]["time"] == int(df.unix_time[0])


def test_plots_reset_each_call_and_bad_pane_rejected():
    fn, _ = compile_strategy(CODE.replace('plot("vol", df["volume"], pane="lower")', 'plot("x", df.close, pane="bad")'))
    try:
        fn(_df())
        assert False
    except ValueError:
        pass
    fn2, _ = compile_strategy("def generate_signals(df):\n    return np.zeros(len(df))")
    fn2(_df())
    assert fn2.plots == {}


EXITS = '''
def generate_signals(df, sl=80, tp=40):
    exits(stop=sl, target=tp, short_stop=100, short_target=50)
    return np.where(np.arange(len(df)) % 2 == 0, 1.0, -1.0) * 0 + 1.0
'''


def test_exits_fill_at_declared_points_and_survive_slicing():
    from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
    fn, err = compile_strategy(EXITS)
    assert err is None
    dt = pd.date_range("2024-01-02", periods=4, freq="5min")
    df = pd.DataFrame({"dt": dt, "timestamp": dt.astype(str), "unix_time": ((dt - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                       "open": [100.0, 100, 100, 100], "high": [100, 101, 150, 100], "low": [100, 99, 99, 100],
                       "close": [100.0, 100, 100, 100], "volume": 1.0})
    sig = fn(df)
    assert sig[1:].exits == {"long_stop": 80.0, "long_target": 40.0, "short_stop": 100.0, "short_target": 50.0,
                             "basis": "points"}
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, tick_size=0.25,
                         commission_value=0, slippage_value=0, process_orders_on_close=True)
    tr = StrategyEngine(s).run(df, sig)["trades"][0]
    assert tr["exit_reason"] == "TP" and tr["exit_price"] == 140.0
    plain, _ = compile_strategy("def generate_signals(df):\n    return np.ones(len(df))")
    assert plain(df).exits is None


FILLS = '''
def generate_signals(df):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    fill(1, 1, c[1], "Long")              # enter on bar 1 close
    fill(2, 0, o[2] - 0, "Exit")          # exit on bar 2 open (same price path as code)
    fill(2, -1, l[2], "Short")            # reverse inside the same bar at its low
    fill(3, 0, h[3], "SL")
    return np.zeros(len(df))
'''


def _ohlc():
    dt = pd.date_range("2024-01-02", periods=5, freq="5min")
    return pd.DataFrame({"dt": dt, "timestamp": dt.astype(str), "unix_time": ((dt - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                         "open": [100.0, 101, 103, 99, 100], "high": [101, 104, 104, 102, 101],
                         "low": [99, 100, 98, 97, 99], "close": [100.5, 102, 99, 101, 100], "volume": 1.0})


def test_fill_executes_exactly_where_code_says():
    from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
    fn, err = compile_strategy(FILLS)
    assert err is None
    df = _ohlc()
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, commission_value=0,
                         slippage_value=0, direction="long_short")
    tr = StrategyEngine(s).run(df, fn(df))["trades"]
    assert [(t["side"], t["entry_price"], t["exit_price"], t["exit_reason"]) for t in tr] == [
        ("BUY", 102.0, 103.0, "Exit"), ("SHORT", 98.0, 102.0, "SL")]
    assert tr[1]["mae"] == -4.0  # bar 3 high 102 against the short from 98


def test_fill_outside_bar_range_is_rejected():
    from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
    fn, _ = compile_strategy("def generate_signals(df):\n    fill(1, 1, 500.0)\n    return np.zeros(len(df))")
    df = _ohlc()
    with pytest.raises(ValueError, match="outside that bar's range"):
        StrategyEngine(StrategySettings()).run(df, fn(df))
