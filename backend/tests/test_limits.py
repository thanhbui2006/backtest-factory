"""Tests for the former known limitations."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings


def frame(o, h, l, c):
    ts = pd.date_range("2024-01-01", periods=len(o), freq="h")
    return pd.DataFrame({"dt": ts, "timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                         "open": o, "high": h, "low": l, "close": c, "volume": 1.0})


FREE = dict(order_size_type="fixed", order_size=1, commission_value=0.0, slippage_value=0.0, initial_capital=1000)


def test_intrabar_drawdown_sees_the_low_inside_a_bar():
    # Long from bar 1's open at 100; bar 2 dips to 80 and closes back at 100.
    df = frame([100, 100, 100, 100.0], [100, 100, 101, 100.0], [100, 100, 80, 100.0], [100, 100, 100, 100.0])
    res = StrategyEngine(StrategySettings(**FREE)).run(df, np.array([1, 1, 1, 1.0]))
    m = res["metrics"]
    assert m["max_drawdown"] == 0.0  # close-to-close never dipped
    assert m["max_drawdown_intrabar"] == pytest.approx(20.0)
    assert res["equity_low"][2] == pytest.approx(980.0)


def test_partial_stop_with_pyramiding_does_not_re_add_until_signal_changes():
    # Two lots: one entered at 100 (stop 90), one at 110 (stop 99). Bar 3 low 98 stops only the second.
    o = [100, 100, 110, 105, 105, 105, 105.0]
    df = frame(o, [100, 100, 110, 106, 106, 106, 106.0], [100, 100, 110, 98, 104, 104, 104.0], o)
    s = StrategySettings(pyramiding=2, stop_loss_pct=10, **FREE)
    res = StrategyEngine(s).run(df, np.array([1, 2, 2, 2, 2, 1, 2.0]))
    entries = [t["entry_time"] for t in res["trades"]]
    stopped = [t for t in res["trades"] if t["exit_reason"] == "SL"]
    assert len(stopped) == 1
    # No re-add while the signal stays at 2 (bars 4 and 5)
    assert entries.count(df["timestamp"][4]) == 0 and entries.count(df["timestamp"][5]) == 0


def test_prop_days_are_built_from_bar_equity_so_overnight_trades_are_split():
    from backend.app.core.prop_firm import days_from_equity
    ts = pd.to_datetime(["2024-01-02 10:00", "2024-01-02 15:00", "2024-01-03 10:00", "2024-01-03 15:00"])
    equity = np.array([1000.0, 1100.0, 900.0, 950.0])
    low = np.array([1000.0, 1050.0, 850.0, 900.0])
    days = days_from_equity(ts.strftime("%Y-%m-%d").tolist(), equity, low, start=1000.0, scale=2.0)
    # Excursions are measured from each bar's starting equity, scaled x2.
    # Day 1: +0, +100 (low 1050 never below 1000). Day 2 carries the open position: -200 with a dip to 850
    # (-250 from 1100), then +50 (low 900 = start of bar). Third value: best excursion; without equity_high it is
    # the bar's own gain.
    assert days == [[(0.0, 0.0, 0.0), (200.0, 0.0, 200.0)], [(-400.0, -500.0, 0.0), (100.0, 0.0, 100.0)]]
    high = np.array([1000.0, 1150.0, 1120.0, 960.0])
    days = days_from_equity(ts.strftime("%Y-%m-%d").tolist(), equity, low, start=1000.0, scale=2.0, equity_high=high)
    assert [st[2] for d in days for st in d] == [0.0, 300.0, 40.0, 120.0]


def test_walk_forward_oos_equals_a_direct_run_with_full_history_signals():
    from backend.app.core.optimizer import WalkForwardConfig, RobustnessCriteria, walk_forward
    from backend.app.core.strategy_runner import compile_strategy
    from backend.app.data.loader import load_dataset
    code = '''
import numpy as np
def generate_signals(df, slow_period=600):
    s = df["close"].rolling(int(slow_period)).mean()
    return np.where(df["close"] > s, 1.0, 0.0)
'''
    ds = ("BTC_USDT_1h.csv", "raw", None, None)
    cfg = WalkForwardConfig(is_days=30, oos_days=10, min_is_trades=0,
                            criteria=RobustnessCriteria(min_trades_per_oos_run=None))
    wf = walk_forward(ds, code, StrategySettings(), {}, cfg, workers=1)
    df = load_dataset(*ds)
    fn, _ = compile_strategy(code)
    full = fn(df)
    run = wf["runs"][0]
    a = int(df["dt"].searchsorted(pd.Timestamp(run["is_end"])))
    b = int(df["dt"].searchsorted(pd.Timestamp(run["oos_end"])))
    direct = StrategyEngine(StrategySettings()).run(df.iloc[a:b].reset_index(drop=True), full[a:b])["metrics"]
    assert run["oos"]["net_profit"] == direct["net_profit"]


def test_whole_contracts_round_down_and_skipped_entries_are_reported():
    o = [5000.0] * 6
    df = frame(o, o, o, o)
    s = StrategySettings(whole_contracts=True, point_value=50, initial_capital=10_000,
                         commission_value=0.0, slippage_value=0.0)  # 100% of equity buys 0.04 ES
    res = StrategyEngine(s).run(df, np.array([0, 1, 1, 0, 0, 0.0]))
    assert res["trades"] == [] and res["metrics"]["skipped_entries"] == 1
    big = StrategySettings(whole_contracts=True, point_value=50, initial_capital=600_000,
                           commission_value=0.0, slippage_value=0.0)  # 2.4 contracts -> 2
    (t,) = StrategyEngine(big).run(df, np.array([0, 1, 1, 0, 0, 0.0]))["trades"]
    assert t["qty"] == 2


def test_wiped_out_account_is_reported_separately_from_sizing_skips():
    o = [100.0, 100.0, 50.0, 50.0, 50.0, 60.0, 60.0]
    df = frame(o, o, o, o)
    s = StrategySettings(order_size_type="fixed", order_size=1, point_value=100, initial_capital=1_000,
                         commission_value=0.0, slippage_value=0.0)
    m = StrategyEngine(s).run(df, np.array([1, 1, 0, 1, 1, 0, 0.0]))["metrics"]
    # Long 1 x $100/pt from 100 to 50 loses $5,000 on a $1,000 account: equity < 0, later entries impossible.
    assert m["ruined_at"] == df["timestamp"][2] and m["skipped_entries"] == 0
