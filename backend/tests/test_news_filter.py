import numpy as np
import pandas as pd
import pytest

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.data import loader


def test_blackout_marks_overlapping_bars():
    starts = np.arange(0, 3600 * 3, 900)  # 15m bars from t=0
    ev = np.array([3600 + 600])  # release at 01:10
    m = loader.news_blackout(starts, ev, before_min=15, after_min=30)  # window 00:55 .. 01:40
    want = [(s < ev[0] + 1800) and (s + 900 > ev[0] - 900) for s in starts]
    assert m.tolist() == want and sum(want) == 4  # 00:45, 01:00, 01:15, 01:30
    assert loader.news_blackout(starts, ev, 0, 0).tolist() == [s <= ev[0] < s + 900 for s in starts]


def _df(n=12):
    t = pd.date_range("2024-01-02 14:00", periods=n, freq="15min")  # treat as UTC wall clock
    close = 100.0 + np.arange(n)
    return pd.DataFrame({"timestamp": t.astype(str), "unix_time": ((t - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                         "utc_unix": ((t - pd.Timestamp(0)) // pd.Timedelta(seconds=1)), "open": close, "high": close + 1,
                         "low": close - 1, "close": close, "volume": 1.0})


@pytest.fixture
def one_event(monkeypatch):
    ev = np.array([pd.Timestamp("2024-01-02 15:00").value // 10**9])  # the 5th bar starts at 15:00
    monkeypatch.setattr(loader, "economic_events", lambda names="": ev)


def _run(sig, **kw):
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, commission_value=0,
                         slippage_value=0, direction="long_short", news_before_min=15, news_after_min=15, **kw)
    return StrategyEngine(s).run(_df(), np.array(sig, dtype=float))


def test_entries_wait_until_blackout_ends(one_event):
    # signal says long from bar 2; fills at the next open; blackout covers bars 3,4,5 (14:45..15:30)
    out = _run([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    t = out["trades"][0]
    assert t["entry_time"] == "2024-01-02 15:30:00" and out["metrics"]["news_blocked_entries"] > 0


def test_exits_still_allowed_and_flatten_closes(one_event):
    held = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    kept = _run(held)
    assert kept["trades"][0]["entry_time"] == "2024-01-02 14:15:00" and kept["trades"][0]["open"]
    flat = _run(held, news_flatten=True)
    first = flat["trades"][0]
    assert first["exit_reason"] == "News" and first["exit_time"] == "2024-01-02 14:45:00"
    assert flat["trades"][1]["entry_time"] == "2024-01-02 15:30:00"  # back in after the window


def test_off_by_default_changes_nothing():
    df = _df()
    sig = np.array([0, 1, 1, 0, -1, -1, 0, 1, 1, 1, 0, 0], dtype=float)
    a = StrategyEngine(StrategySettings()).run(df, sig)
    b = StrategyEngine(StrategySettings()).run(df.drop(columns="utc_unix"), sig)
    assert a["trades"] == b["trades"] and np.array_equal(a["equity"], b["equity"])


def test_event_day_is_skipped_and_flattened(monkeypatch):
    monkeypatch.setattr(loader, "event_days", lambda names: frozenset({20240103}))
    t = pd.date_range("2024-01-02 15:00", periods=6, freq="12h")  # Jan 2 15:00 .. Jan 5 03:00
    close = 100.0 + np.arange(6)
    df = pd.DataFrame({"timestamp": t.astype(str), "unix_time": ((t - pd.Timestamp(0)) // pd.Timedelta(seconds=1)), "open": close,
                       "high": close + 1, "low": close - 1, "close": close, "volume": 1.0,
                       "trade_day": [20240102, 20240103, 20240103, 20240104, 20240104, 20240105]})
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, commission_value=0,
                         slippage_value=0, skip_event_days="fomc", process_orders_on_close=True)
    tr = StrategyEngine(s).run(df, np.ones(6))["trades"]  # long from Jan 2's close
    assert tr[0]["exit_reason"] == "Event day" and tr[0]["exit_time"] == "2024-01-03 03:00:00"
    assert tr[1]["entry_time"] == "2024-01-04 03:00:00"  # first bar of the next normal day
