"""Randomised engine runs: accounting identities that must hold for every configuration."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import Signals


def _bars(rng, n):
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    close = np.maximum(close, 5)
    open_ = np.maximum(np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 0.4, n), 1)
    high = np.maximum(open_, close) + rng.uniform(0, 1.5, n)
    low = np.maximum(np.minimum(open_, close) - rng.uniform(0, 1.5, n), 0.5)
    t = pd.date_range("2024-01-02", periods=n, freq="15min")
    return pd.DataFrame({"timestamp": t.astype(str), "unix_time": ((t - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                         "utc_unix": ((t - pd.Timestamp(0)) // pd.Timedelta(seconds=1)), "open": open_, "high": high, "low": low,
                         "close": close, "volume": 1.0})


def _settings(rng):
    p = int(rng.integers(1, 4))
    basis = str(rng.choice(["price", "capital", "points"]))
    sl = float(rng.choice([0, 0.5, 1.5])) * (3 if basis == "points" else 1)
    tp = float(rng.choice([0, 0.8, 2.0])) * (3 if basis == "points" else 1)
    return StrategySettings(
        initial_capital=float(rng.choice([5e4, 1e6])), order_size_type=str(rng.choice(["fixed", "percent_of_equity", "cash"])),
        order_size=float(rng.choice([1, 2, 30])), pyramiding=p,
        commission_type=str(rng.choice(["percent", "cash_per_order", "cash_per_contract"])),
        commission_value=float(rng.choice([0, 0.05, 2.5])), slippage_type=str(rng.choice(["percent", "ticks"])),
        slippage_value=float(rng.choice([0, 0.02, 1])), tick_size=0.25,
        process_orders_on_close=bool(rng.integers(0, 2)), direction=str(rng.choice(["long_only", "long_short", "short_only"])),
        stop_loss_pct=sl, take_profit_pct=tp, trailing_stop_pct=float(rng.choice([0, 0, 1.0])), stop_basis=basis,
        point_value=float(rng.choice([1, 20])), whole_contracts=bool(rng.integers(0, 2)))


def _signals(rng, df, s):
    n = len(df)
    if rng.random() < 0.3:  # explicit fills
        sig = np.zeros(n).view(Signals)
        fills = []
        for i in sorted(rng.choice(n, size=min(n, 40), replace=False)):
            price = float(rng.uniform(df["low"][i], df["high"][i]))
            fills.append((int(i), int(rng.integers(-s.pyramiding, s.pyramiding + 1)), price, str(rng.choice(["", "TP", "SL"]))))
        sig.fills = fills
        return sig
    return np.repeat(rng.integers(-s.pyramiding, s.pyramiding + 1, n // 7 + 1), 7)[:n].astype(float)


@pytest.mark.parametrize("seed", range(300))
def test_accounting_identities_hold(seed):
    rng = np.random.default_rng(seed)
    df = _bars(rng, int(rng.integers(30, 250)))
    s = _settings(rng)
    out = StrategyEngine(s).run(df, _signals(rng, df, s))
    trades, eq, m = out["trades"], out["equity"], out["metrics"]
    total = sum(t["pnl"] for t in trades)  # closed + open (open marked at the last close)
    assert total == pytest.approx(eq[-1] - s.initial_capital, abs=0.05 + 1e-6 * abs(eq[-1])), seed
    assert sum(t["commission"] for t in trades) == pytest.approx(m["commission_paid"], abs=0.05), seed
    assert np.all(out["equity_low"] <= eq + 1e-6), seed
    assert np.all(out["equity_high"] >= eq - 1e-6), seed
    lo, hi = df["low"].min(), df["high"].max()
    slip = (hi * s.slippage_value / 100 + s.tick_size if s.slippage_type == "percent"  # rounded up to the tick grid
            else s.slippage_value * s.tick_size) * 1.01 + 1e-9
    for t in trades:
        assert lo - slip <= t["entry_price"] <= hi + slip and lo - slip <= t["exit_price"] <= hi + slip, (seed, t)
        if s.direction == "long_only":
            assert t["side"] == "BUY"
        if s.direction == "short_only":
            assert t["side"] == "SHORT"
    open_lots = [t for t in trades if t["open"]]
    assert len(open_lots) <= s.pyramiding
