"""Independent linear-algebra oracle for the event-driven engine.

With fixed size, no SL/TP and next-bar-open fills, mark-to-market equity is linear in the position vector:
    p_t      = signal_{t-1}                      (position held during bar t)
    dE_t     = pv*q*[p_{t-1}(O_t - C_{t-1}) + p_t(C_t - O_t)] - fee*q*|p_t - p_{t-1}|
    E        = E_0 + cumsum(dE)
Slippage s per side shifts every fill against the trade: an extra -pv*q*s*|p_t - p_{t-1}|.
"""
import numpy as np
import pandas as pd
import pytest

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings


def oracle_equity(o, c, signals, capital, qty, pv, fee, slip):
    p = np.concatenate(([0.0], signals[:-1]))
    p_prev = np.concatenate(([0.0], p[:-1]))
    c_prev = np.concatenate(([o[0]], c[:-1]))
    turnover = np.abs(p - p_prev)
    d_e = pv * qty * (p_prev * (o - c_prev) + p * (c - o)) - fee * qty * turnover - pv * qty * slip * turnover
    return capital + np.cumsum(d_e)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("direction", ["long_only", "long_short"])
def test_engine_matches_linear_oracle(seed, direction):
    rng = np.random.default_rng(seed)
    n = 3000
    close = 15000 + np.cumsum(rng.normal(0, 10, n))
    open_ = np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 3, n)  # gaps between bars
    high = np.maximum(open_, close) + rng.uniform(0, 5, n)
    low = np.minimum(open_, close) - rng.uniform(0, 5, n)
    ts = pd.date_range("2024-01-01", periods=n, freq="15min")
    df = pd.DataFrame({"timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                       "open": open_, "high": high, "low": low, "close": close, "volume": 1.0})
    lo = 0 if direction == "long_only" else -1
    signals = rng.integers(lo, 2, n).astype(float)

    qty, pv, fee, slip = 2.0, 20.0, 2.5, 0.25
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=qty, point_value=pv,
                         commission_type="cash_per_contract", commission_value=fee,
                         slippage_type="ticks", slippage_value=1, tick_size=slip, direction=direction)
    res = StrategyEngine(s).run(df, signals)
    expected = oracle_equity(open_, close, signals, 1e6, qty, pv, fee, slip)
    np.testing.assert_allclose(res["equity"], expected, rtol=0, atol=1e-6)
    # Closed + open trade P&L must reconcile with the final equity exactly.
    assert sum(t["pnl"] for t in res["trades"]) == pytest.approx(expected[-1] - 1e6, abs=0.01 * len(res["trades"]))


@pytest.mark.parametrize("seed", range(5))
def test_stop_and_target_exits_match_first_touch_oracle(seed):
    rng = np.random.default_rng(100 + seed)
    n = 6000  # ~150 signal blocks; after an SL/TP the engine waits for the next block
    close = 15000 + np.cumsum(rng.normal(0, 15, n))
    open_ = np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 8, n)
    high = np.maximum(open_, close) + rng.uniform(0, 20, n)
    low = np.minimum(open_, close) - rng.uniform(0, 20, n)
    ts = pd.date_range("2024-01-01", periods=n, freq="15min")
    df = pd.DataFrame({"timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                       "open": open_, "high": high, "low": low, "close": close, "volume": 1.0})
    signals = np.repeat(rng.integers(-1, 2, n // 40 + 1), 40)[:n].astype(float)  # positions held for 40 bars
    sl, tp = 0.4, 0.6
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, point_value=20,
                         commission_value=0.0, slippage_value=0.0, direction="long_short",
                         stop_loss_pct=sl, take_profit_pct=tp)
    res = StrategyEngine(s).run(df, signals)
    idx = {t: i for i, t in enumerate(df["timestamp"])}
    checked = 0
    for t in res["trades"]:
        if t["open"] or t["exit_reason"] not in ("SL", "TP"):
            continue
        side = 1 if t["side"] == "BUY" else -1
        e, a, b = t["entry_price"], idx[t["entry_time"]], idx[t["exit_time"]]
        # levels sit on the exchange price grid (default tick 0.01)
        stop, target = (round(x / 0.01) * 0.01 for x in (e * (1 - side * sl / 100), e * (1 + side * tp / 100)))
        hit_stop = (low <= stop) if side > 0 else (high >= stop)
        hit_tp = (high >= target) if side > 0 else (low <= target)
        touched = np.flatnonzero((hit_stop | hit_tp)[a:b + 1])
        assert touched[0] + a == b, f"exit at bar {b}, but a level was touched first at bar {touched[0] + a}"
        level = stop if t["exit_reason"] == "SL" else target
        gapped = (open_[b] <= level) if (side > 0) == (t["exit_reason"] == "SL") else (open_[b] >= level)
        expected = open_[b] if gapped and b > a else level
        assert t["exit_price"] == pytest.approx(expected, abs=1e-3)
        checked += 1
    assert checked > 50
    assert sum(t["pnl"] for t in res["trades"]) == pytest.approx(res["equity"][-1] - 1e6, abs=0.01 * len(res["trades"]))


def test_target_is_rounded_to_tick():
    # GC-like: short at 4685.9, 2.4% target = 4573.4384 -> must fill on the 0.1 grid at 4573.4
    ts = pd.date_range("2024-01-01", periods=3, freq="5min")
    df = pd.DataFrame({"timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                       "open": [4685.9, 4685.9, 4600.0], "high": [4686, 4690, 4600], "low": [4685, 4680, 4570],
                       "close": [4685.9, 4685.0, 4575.0], "volume": 1.0})
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, point_value=100,
                         tick_size=0.1, commission_value=0.0, slippage_value=0.0, direction="long_short",
                         take_profit_pct=2.4, process_orders_on_close=True)
    tr = StrategyEngine(s).run(df, np.array([-1.0, -1.0, -1.0]))["trades"][0]
    assert tr["exit_reason"] == "TP" and tr["exit_price"] == pytest.approx(4573.4)


def test_capital_basis_stop_and_target_in_dollars():
    # 75k capital, GC $100/pt, 1 contract: SL 1.2% = $900 = 9 pts, TP 2.4% = $1800 = 18 pts
    ts = pd.date_range("2024-01-01", periods=4, freq="5min")
    def run(low, high):
        df = pd.DataFrame({"timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                           "open": [2000.0] * 4, "high": [2000, 2001, high, 2000], "low": [2000, 1999, low, 2000],
                           "close": [2000.0] * 4, "volume": 1.0})
        s = StrategySettings(initial_capital=75000, order_size_type="fixed", order_size=1, point_value=100,
                             tick_size=0.1, commission_value=0.0, slippage_value=0.0, direction="long_only",
                             stop_loss_pct=1.2, take_profit_pct=2.4, stop_basis="capital", process_orders_on_close=True)
        return StrategyEngine(s).run(df, np.ones(4))["trades"][0]
    sl = run(1990.0, 2001.0)
    assert sl["exit_reason"] == "SL" and sl["exit_price"] == pytest.approx(1991.0) and sl["pnl"] == pytest.approx(-900)
    tp = run(1999.0, 2020.0)
    assert tp["exit_reason"] == "TP" and tp["exit_price"] == pytest.approx(2018.0) and tp["pnl"] == pytest.approx(1800)


def test_points_basis_stop_fills_at_level():
    ts = pd.date_range("2024-01-01", periods=4, freq="5min")
    df = pd.DataFrame({"timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                       "open": [29300.0, 29300, 29250, 29200], "high": [29300, 29310, 29260, 29210],
                       "low": [29300, 29290, 29150, 29190], "close": [29300, 29300, 29200, 29200], "volume": 1.0})
    s = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, point_value=20, tick_size=0.25,
                         commission_value=0.0, slippage_value=0.0, direction="long_only", stop_loss_pct=80,
                         take_profit_pct=40, stop_basis="points", process_orders_on_close=True)
    tr = StrategyEngine(s).run(df, np.ones(4))["trades"][0]
    assert tr["exit_reason"] == "SL" and tr["exit_price"] == pytest.approx(29220.0) and tr["pnl"] == pytest.approx(-1600)
