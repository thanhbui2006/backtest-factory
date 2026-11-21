import numpy as np
import pandas as pd
import pytest

from backend.app.core import workshop as ws


def _df(n=1500, seed=0, drift=0.0):
    idx = pd.bdate_range("2012-01-02", periods=n)
    rng = np.random.default_rng(seed)
    c = 3000 + np.cumsum(drift + rng.normal(0, 10, n))
    return pd.DataFrame({"open": c, "high": c + 5, "low": c - 5, "close": c, "volume": 1000.0}, index=idx)


def test_source_is_causal_and_matches_hand_formula():
    df = _df()
    src = ws.build_source([{"block": "tsmom", "params": {"lookback": 20}}])
    s = ws.run_source(src, df)
    expect = np.sign(df["close"] - df["close"].shift(20)).fillna(0.0).to_numpy()
    np.testing.assert_array_equal(s, expect)
    for blk in ws.BLOCKS:                                     # changing the future never changes the past
        src = ws.build_source([{"block": blk}])
        a = ws.run_source(src, df)
        d2 = df.copy(); d2.iloc[1200:, :4] += 400
        b = ws.run_source(src, d2)
        np.testing.assert_allclose(a[:1200], b[:1200], err_msg=blk, equal_nan=True)
        assert np.nanmax(np.abs(a)) <= 1


def test_source_rejects_non_numeric_and_unknown():
    with pytest.raises(ValueError):
        ws.build_source([{"block": "tsmom", "params": {"lookback": "__import__('os')"}}])
    with pytest.raises(ValueError):
        ws.build_source([{"block": "rm -rf"}])
    with pytest.raises(ValueError):
        ws.build_source([{"block": "tsmom", "params": {"lookback": 10 ** 9}}])


def test_combine_mean_weights():
    df = _df()
    src = ws.build_source([{"block": "tsmom", "params": {"lookback": 20}, "weight": 3},
                           {"block": "meanrev_z", "params": {"n": 20}, "weight": 1}])
    a = ws.run_source(ws.build_source([{"block": "tsmom", "params": {"lookback": 20}}]), df)
    b = ws.run_source(ws.build_source([{"block": "meanrev_z", "params": {"n": 20}}]), df)
    np.testing.assert_allclose(ws.run_source(src, df), np.clip((3 * a + b) / 4, -1, 1))


def test_backtest_costs_and_lag():
    df = _df(drift=1.0)
    inst = {"X": {"point_value": 50.0, "tick": 0.25}}
    src = ws.build_source([{"block": "tsmom", "params": {"lookback": 20}}])
    P = ws.backtest({"X": df}, inst, src, {"method": "fixed", "contracts": 1}, "bar", {"commission": 0, "slippage_ticks": 0}, 1e6)
    sig = pd.Series(ws.run_source(src, df), index=df.index)
    expect = (sig.shift(1).fillna(0) * df["close"].diff().fillna(0) * 50)          # position from the prior bar
    pd.testing.assert_series_equal(P["gross"], expect.groupby(df.index.normalize()).sum(), check_names=False)
    P2 = ws.backtest({"X": df}, inst, src, {"method": "fixed", "contracts": 1}, "bar", {"commission": 2.5, "slippage_ticks": 1}, 1e6)
    flips = sig.diff().abs().fillna(sig.abs()).sum()
    assert P2["cost"].sum() == pytest.approx(flips * (2.5 + 0.25 * 50))


def test_ledger_counts_trials_and_oos_views(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, "LEDGER_DIR", str(tmp_path))
    df = _df(n=2500, drift=0.5)
    inst = {"X": {"point_value": 50.0, "tick": 0.25}}
    spec = {"name": "t1", "is_end": "2019-12-31", "symbols": ["X"], "timeframe": "1D", "rebalance": "monthly",
            "sizing": {"method": "vol_target", "target": 0.1},
            "hypothesis": {"mechanism": "m", "prediction": "p", "falsifier": "f"},
            "signals": [{"block": "tsmom", "params": {"lookback": 60}}]}
    r1 = ws.evaluate(spec, {"X": df}, inst)
    assert r1["n_trials"] == 1 and r1["gates"][0]["pass"] and r1["oos"] is None
    spec["signals"][0]["params"]["lookback"] = 120
    r2 = ws.evaluate(spec, {"X": df}, inst)
    assert r2["n_trials"] == 2
    r3 = ws.evaluate(spec, {"X": df}, inst)                     # same design again: not a new trial
    assert r3["n_trials"] == 2
    spec["grid"] = {"block_index": 0, "param": "lookback", "values": [40, 80, 160]}
    r4 = ws.evaluate(spec, {"X": df}, inst)
    assert r4["n_trials"] == 5 and r4["grid"]["pbo"] is not None   # 40, 80, 160 are new (120, 60 already)
    spec["show_oos"] = True
    assert ws.evaluate(spec, {"X": df}, inst)["oos_views"] == 1
    assert ws.evaluate(spec, {"X": df}, inst)["oos_views"] == 2


def test_g3_plateau_gate():
    flat = {"rows": [{"sharpe": s} for s in (0.54, 0.58, 0.64, 0.68, 0.72)], "stability": 0.88, "pbo": {"pbo": 0.64}}
    g = ws.g3_gate(flat)
    assert g["pass"] and "giữa vùng" in g["detail"]                 # flat plateau: robust, pick a central value
    spike = {"rows": [{"sharpe": s} for s in (-0.2, 0.1, 1.5, 0.0, -0.1)], "stability": 0.0, "pbo": {"pbo": 0.1}}
    assert not ws.g3_gate(spike)["pass"]
    assert ws.g3_gate(None)["pass"] is None


def test_new_blocks_match_hand_formulas():
    df = _df(n=800, seed=3)
    c = df["close"].to_numpy()
    run = lambda b, p: ws.run_source(ws.build_source([{"block": b, "params": p}]), df)
    # RSI, Wilder smoothing by hand: avg_t = avg_{t-1} + (x_t - avg_{t-1}) / n, seeded with the first change
    n = 14; d = np.diff(c); up = np.zeros(len(d)); dn = np.zeros(len(d)); up[0], dn[0] = max(d[0], 0), max(-d[0], 0)
    for t in range(1, len(d)):
        up[t] = up[t - 1] + (max(d[t], 0) - up[t - 1]) / n; dn[t] = dn[t - 1] + (max(-d[t], 0) - dn[t - 1]) / n
    rsi = 100 - 100 / (1 + up / dn)
    np.testing.assert_allclose(run("rsi_rev", {"n": n, "band": 20.0})[1:], np.clip(-(rsi - 50) / 20, -1, 1), atol=1e-9)
    # channel position: +1 at a fresh n-bar high of the highs
    s = run("high52", {"n": 63})
    hi = df["high"].rolling(63).max(); lo = df["low"].rolling(63).min()
    np.testing.assert_allclose(s[62:], np.clip(2 * (c[62:] - lo[62:]) / (hi[62:] - lo[62:]) - 1, -1, 1))
    # EWMAC: same sign as the EMA difference, bounded
    e = run("ewmac", {"fast": 16, "slow": 64})
    diff = df["close"].ewm(span=16).mean() - df["close"].ewm(span=64).mean()
    ok = ~np.isnan(e) & (e != 0)
    assert np.all(np.sign(e[ok]) == np.sign(diff.to_numpy()[ok])) and np.nanmax(np.abs(e)) <= 1
    v = run("vol_managed", {"n": 20})
    assert np.nanmin(v) >= 0 and np.nanmax(v) <= 1


@pytest.mark.parametrize("sig,reb,flt", [
    ([{"block": "tsmom", "params": {"lookback": 120}}], "monthly", "none"),
    ([{"block": "rsi_rev", "params": {"n": 14, "band": 20.0}}, {"block": "ewmac", "params": {"fast": 16, "slow": 64}}], "weekly", "vol_low"),
    ([{"block": "high52", "params": {"n": 63}}], "bar", "trend_align"),
    ([{"block": "tsmom", "params": {"lookback": 60}}], "weekly", "gk"),
])
def test_exported_code_reproduces_dev_pnl_in_test_engine(sig, reb, flt):
    """Two independent engines, one strategy: the Dev vectorized backtest and the Test app's bar-by-bar engine must
    give the same net P&L to the cent when the Test settings named in the export are used."""
    from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
    from backend.app.core.strategy_runner import compile_strategy
    df = _df(n=1600, seed=7, drift=0.3)
    raw = df.reset_index().rename(columns={"index": "dt"})
    raw["trade_day"] = raw["dt"].dt.strftime("%Y%m%d").astype(int)
    raw["timestamp"] = raw["dt"].dt.strftime("%Y-%m-%d %H:%M:%S"); raw["unix_time"] = raw["dt"].astype("int64") // 10 ** 9
    vol_est = "gk" if flt == "gk" else "ewma"
    src = ws.build_source(sig, "mean", "none" if flt == "gk" else flt)
    sizing, costs = {"method": "vol_target", "target": 0.10, "vol_est": vol_est}, {"commission": 2.5, "slippage_ticks": 1.0}
    P = ws.backtest({"X": df}, {"X": {"point_value": 50.0, "tick": 0.25}}, src, sizing, reb, costs, 1e6, step=1.0)
    fn, err = compile_strategy(ws.export_for_test(src, sizing, reb, 1e6, 50.0, 1))
    assert not err, err
    s = fn(raw.copy())
    assert np.all(s == np.round(s))                                       # whole contracts only
    st = StrategySettings(initial_capital=1e6, order_size_type="fixed", order_size=1, pyramiding=max(1, int(np.abs(s).max())),
                          commission_type="cash_per_contract", commission_value=2.5, slippage_type="ticks", slippage_value=1,
                          tick_size=0.25, process_orders_on_close=True, direction="long_short", point_value=50.0)
    r = StrategyEngine(st).run(raw, s)
    assert r["equity"][-1] - 1e6 == pytest.approx(float((P["gross"] - P["cost"]).sum()), abs=0.01)
