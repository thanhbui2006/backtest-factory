"""Signal lab and execution overlay (Zarattini & Pagani 2026 idea, generalised)."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core.overlay import _execute, _Fine, _run, build_fills, compare, targets
from backend.app.core.signal_lab import _bh, cost_in_ticks, scan
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.core.templates import SMA_CROSS
from backend.app.data.loader import load_dataset

S = StrategySettings(direction="long_short", order_size_type="fixed", order_size=1, commission_type="cash_per_contract",
                     commission_value=1.0, slippage_type="ticks", slippage_value=1, tick_size=0.01)


def _fine(o, c, h=None, l=None, day=None):
    o, c = np.asarray(o, float), np.asarray(c, float)
    df = pd.DataFrame({"unix_time": np.arange(len(o)) * 60, "open": o, "close": c,
                       "high": np.maximum(o, c) if h is None else h, "low": np.minimum(o, c) if l is None else l,
                       "trade_day": np.ones(len(o), int) if day is None else day})
    return _Fine(df)


def test_base_fills_reproduce_the_engine_exactly():
    df = load_dataset("BTC_USDT_1h.csv", "4h")
    fn, _ = compile_strategy(SMA_CROSS)
    t = targets(np.where(fn(df.copy()) > 0, 1.0, -1.0), "long_short")
    a = StrategyEngine(S).run(df, t)
    b = _run(df, t, build_fills(df, None, t, None, 0.01)[0], S)
    # P&L, prices and every money metric match; only MAE/MFE differ: an explicit fill cannot know it happened at the
    # open, so the engine starts its excursion from the next bar
    skip = lambda d: {k: v for k, v in d.items() if "mae" not in k and "mfe" not in k and k != "by_side"}
    assert skip(a["metrics"]) == skip(b["metrics"])
    assert [skip(t) for t in a["trades"]] == [skip(t) for t in b["trades"]]
    assert np.array_equal(a["equity"], b["equity"])


def test_pullback_waits_for_n_bars_against_the_order():
    fb = _fine([10, 11, 12, 11.5, 11, 10.5, 11], [11, 12, 11.5, 11, 10.5, 11, 12])  # up, up, down, down, down, up
    # a buy from bar 0 needs 2 down bars after the decision: bars 2 and 3, so it fills at bar 4's open
    assert _execute(fb, 0, 1, {"mode": "pullback", "n": 2, "max_wait": 6}, 0.01) == (4, 11.0, 4)
    # max wait reached first: market at the open of start + max_wait
    assert _execute(fb, 0, 1, {"mode": "pullback", "n": 3, "max_wait": 3}, 0.01) == (3, 11.5, 3)
    # chase: price ran 150 ticks the order's way by bar 1's close -> market at bar 2's open
    assert _execute(fb, 0, 1, {"mode": "pullback", "n": 2, "max_wait": 6, "chase": 150}, 0.01) == (2, 12.0, 2)


def test_limit_fills_at_the_limit_or_the_gap_open_and_never_across_sessions():
    o = [100, 100.5, 99.0, 101]
    fb = _fine(o, [100.5, 100.2, 99.5, 101], h=[100.6, 100.6, 99.6, 101], l=[99.95, 99.97, 98.9, 100.9])
    assert _execute(fb, 0, 1, {"mode": "limit", "offset": 2, "max_wait": 3}, 0.01) == (0, 99.98, 0)
    assert _execute(fb, 1, 1, {"mode": "limit", "offset": 20, "max_wait": 3}, 0.01) == (1, 100.3, 0)  # touched in bar 1
    assert _execute(fb, 1, 1, {"mode": "limit", "offset": 60, "max_wait": 3}, 0.01) == (2, 99.0, 1)   # gap through: open
    fb2 = _fine(o, o, h=[101] * 4, l=[100.5, 100.5, 98, 98], day=[1, 1, 2, 2])
    assert _execute(fb2, 0, 1, {"mode": "limit", "offset": 10, "max_wait": 3}, 0.01) == (1, 100.5, 1)  # stops at the session end


def test_overlay_with_zero_wait_equals_base_and_reports_consistently():
    df = load_dataset("BTC_USDT_1h.csv", "4h")
    fine = _Fine(load_dataset("BTC_USDT_1h.csv", "1h"))
    fn, _ = compile_strategy(SMA_CROSS)
    t = targets(np.where(fn(df.copy()) > 0, 1.0, -1.0), "long_short")
    same = compare(df, fine, t, S, {"mode": "pullback", "n": 1, "max_wait": 0, "apply": "both"})
    assert same["net_diff"] == 0 and same["missed"] == 0 and same["improve_ticks_mean"] == 0
    r = compare(df, fine, t, S, {"mode": "limit", "offset": 50, "max_wait": 3, "apply": "both"})
    assert r["decisions"] == len([1 for i in range(1, len(t)) if t[i] != t[i - 1]]) + (t[0] != 0) - (t[-1] != t[-2])
    assert r["daily_diff_ci95"][0] <= r["daily_diff_ci95"][1]


def test_signal_lab_sign_convention_and_classes():
    rng = np.random.default_rng(0)
    n = 4000
    step = np.zeros(n)
    for i in range(1, n):  # strong one-bar reversal: each move partly undoes the previous one
        step[i] = -0.6 * step[i - 1] + rng.normal(0, 1)
    c = 1000 + np.cumsum(step)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "close": c, "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1,
                       "volume": np.ones(n), "trade_day": np.repeat(np.arange(n // 100), 100)})
    r = scan(df, tick=0.25, cost_ticks=100.0, horizons=(1,))
    last = next(x for x in r["rows"] if x["signal"] == "last_bar")
    assert last["direction"] == "reversal" and last["mean_ticks"] < 0 and last["class"] == "informational"
    assert scan(df, tick=0.25, cost_ticks=0.01, horizons=(1,))["rows"][0]["class"] == "monetizable"


def test_bh_and_cost():
    assert _bh([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.0533333, 0.0533333, 0.5], rel=1e-5)
    s = dict(tick_size=0.25, point_value=20, commission_type="cash_per_contract", commission_value=2.5,
             slippage_type="ticks", slippage_value=1)
    assert cost_in_ticks(s, 15000) == pytest.approx(2 * 2.5 / 5 + 2)


def test_limit_touch_without_trade_through_does_not_fill():
    # limit at 99.98: a low of exactly 99.98 only touches it, so the order waits and fills at market on timeout
    fb = _fine([100, 100, 100], [100, 100, 100], h=[100.1] * 3, l=[99.98, 99.98, 99.99])
    assert _execute(fb, 0, 1, {"mode": "limit", "offset": 2, "max_wait": 2}, 0.01) == (2, 100.0, 2)
