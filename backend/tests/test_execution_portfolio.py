"""Range / impact slippage, volume cap, portfolio allocation."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core.portfolio import _risk_parity, allocation_multiples, combine
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings, add_liquidity_columns


def frame(n=60, vol=100.0):
    c = 100 + np.arange(n, dtype=float)
    return pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c + 1, "volume": np.full(n, vol),
                         "timestamp": [str(i) for i in range(n)], "unix_time": np.arange(n) * 60,
                         "trade_day": np.arange(n) // 5})


def run(df, sig, **kw):
    base = dict(order_size_type="fixed", order_size=1, commission_value=0, tick_size=0.25, slippage_value=0)
    return StrategyEngine(StrategySettings(**{**base, **kw})).run(df, np.asarray(sig, float))


def sig_one_trade(n=60, a=30, b=40):
    s = np.zeros(n)
    s[a:b] = 1
    return s


def test_range_slippage_uses_only_the_previous_bar_and_the_tick_grid():
    df = frame()
    t = run(df, sig_one_trade(), slippage_type="range", slippage_value=10)["trades"][0]
    # previous range 4 x 10% = 0.4, up to the tick grid = 0.5
    assert t["entry_price"] == df["open"][31] + 0.5 and t["exit_price"] == df["open"][41] - 0.5
    later = df.copy()
    later.loc[31, ["high"]] = 500.0                       # the fill bar's own range must not matter
    assert run(later, sig_one_trade(), slippage_type="range", slippage_value=10)["trades"][0]["entry_price"] == t["entry_price"]


def test_impact_follows_square_root_law_and_history_is_causal():
    df = frame(vol=10.0)
    liq = add_liquidity_columns(df)
    # sigma needs two past daily changes (3 sessions); then an expanding estimate until the full window exists
    assert np.isnan(liq["liq_sigma"][:15]).all() and liq["liq_sigma"][15:25].notna().all()
    assert liq["liq_adv"][30] == 50.0                                                  # 5 bars x 10 per session
    sigma = liq["liq_sigma"][31]
    a = run(df, sig_one_trade(), slippage_type="impact", slippage_value=1, order_size=4, tick_size=0.0001)["trades"][0]
    assert a["entry_price"] - df["open"][31] == pytest.approx(sigma * np.sqrt(4 / 50), abs=2e-4)
    changed = df.copy()
    changed.loc[50:, "volume"] = 1e6                      # future volume must not change the inputs at bar 31
    assert add_liquidity_columns(changed)["liq_adv"][31] == liq["liq_adv"][31]
    with pytest.raises(ValueError, match="need volume"):
        run(df.assign(volume=0.0), sig_one_trade(), slippage_type="impact", slippage_value=1)


def test_volume_cap_clips_entries_refuses_without_history_and_flags_large_exits():
    df = frame(vol=10.0)
    out = run(df, sig_one_trade(), order_size=5, max_volume_pct=10)     # 10% of 10 = 1 contract
    assert out["trades"][0]["qty"] == 1 and out["metrics"]["capacity_clipped_entries"] == 1
    assert out["metrics"]["exits_over_capacity"] == 0
    first = run(df, np.ones(60), max_volume_pct=10)                     # bar 1 has one bar of history; bar 0 none
    assert first["trades"][0]["entry_time"] == "1"
    spike = df.copy()
    spike.loc[32:, "volume"] = 0.0                                      # liquidity vanishes while in the trade
    late = run(spike, sig_one_trade(), max_volume_pct=10)
    assert late["trades"][0]["open"] is False and late["metrics"]["exits_over_capacity"] == 1  # mean 5.5 x 10% < 1: filled anyway, flagged
    dry = df.copy()
    dry.loc[10:, "volume"] = 0.0
    assert run(dry, sig_one_trade(a=35, b=45), max_volume_pct=10)["metrics"]["total_trades"] == 0


def test_defaults_are_untouched():
    df = frame()
    a = run(df, sig_one_trade(), slippage_type="ticks", slippage_value=1)
    b = run(df.assign(volume=0.0), sig_one_trade(), slippage_type="ticks", slippage_value=1)  # volume not needed
    assert a["trades"] == b["trades"]


def days(n):
    return np.array([int(d.strftime("%Y%m%d")) for d in pd.bdate_range("2024-01-01", periods=n)])


def test_risk_parity_equalises_risk_contributions_even_with_negative_correlation():
    cov = np.array([[4.0, -1.0, 0.2], [-1.0, 1.0, 0.1], [0.2, 0.1, 0.25]])
    w = _risk_parity(cov)
    rc = w * (cov @ w)
    assert (w > 0).all() and w.sum() == pytest.approx(1) and rc == pytest.approx(np.full(3, rc[0]), rel=1e-8)


@pytest.mark.parametrize("mode", ["inverse_vol", "risk_parity"])
def test_multiples_never_use_future_pnl_and_respect_limits(mode):
    rng = np.random.default_rng(0)
    pnl = rng.normal(0, [[10], [50], [100]], (3, 300))
    d = days(300)
    m = allocation_multiples(pnl, d, 1e5, mode, "monthly", 60, 10.0, 2.0, 4.0)
    cut = 200
    future = pnl.copy()
    future[:, cut:] *= 50
    m2 = allocation_multiples(future, d, 1e5, mode, "monthly", 60, 10.0, 2.0, 4.0)
    assert np.array_equal(m[:, :cut + 1], m2[:, :cut + 1])       # a change from day 200 can only act after a later rebalance
    assert m.max() <= 2.0 + 1e-12 and m.sum(axis=0).max() <= 4.0 + 1e-9
    assert (m[:, :60] == m[0, 0]).all()                           # still at the start size before the lookback fills


def test_vol_target_reaches_the_target_on_stationary_pnl():
    rng = np.random.default_rng(1)
    pnl = rng.normal(0, 100, (2, 2000))
    m = allocation_multiples(pnl, days(2000), 1e5, "as_backtested", "monthly", 120, 10.0, 100.0)
    real = (pnl * m)[:, 200:].sum(axis=0).std() * np.sqrt(252)
    assert real == pytest.approx(1e4, rel=0.1)


def test_as_backtested_is_exactly_the_old_sum():
    d = [int(x) for x in days(5)]
    a = [{"name": "A", "initial_capital": 100.0, "days": d, "equity": [101, 103, 102, 104, 107]},
         {"name": "B", "initial_capital": 100.0, "days": d, "equity": [99, 98, 101, 102, 100]}]
    out = combine(a, 1000.0)
    assert out["equity"] == [1000 + 1 - 1, 1001.0, 1003.0, 1006.0, 1007.0]
    assert [r["last_multiple"] for r in out["assets"]] == [1.0, 1.0]
