"""Intraday blocks: discrete targets, causal (truncating the data never changes a past target), shift-invariant."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core import intraday_blocks as IB


def synth(days=12, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-03-03 18:00", periods=days * 24 * 12, freq="5min")
    ts = ts[~((ts.hour == 17))]  # CME break
    ts = ts[ts.dayofweek < 5]
    c = 18_000 + shift + np.cumsum(rng.normal(0, 4, len(ts)))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + rng.uniform(0, 3, len(ts))
    l = np.minimum(o, c) - rng.uniform(0, 3, len(ts))
    return pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "open": o, "high": h, "low": l, "close": c,
                         "volume": rng.integers(100, 1000, len(ts)).astype(float)})


@pytest.mark.parametrize("name", list(IB.BLOCKS))
def test_block_causal_discrete_invariant(name):
    df = synth()
    p = {k: v[0] for k, v in IB.BLOCKS[name]["grid"].items()}
    full = IB.target(name, df, **p)
    assert set(np.unique(full)) <= {-1, 0, 1}
    for cut in (len(df) // 3, len(df) // 2 + 7, len(df) - 50):  # mid-session cuts
        part = IB.target(name, df.iloc[:cut].reset_index(drop=True), **p)
        assert np.array_equal(part, full[:cut]), f"{name} changes past targets when data is cut at {cut}"
    shifted = IB.target(name, synth(shift=5_000.0), **p)
    assert np.array_equal(shifted, full), f"{name} depends on the price level (back-adjustment)"


def test_some_blocks_trade():
    df = synth(days=30)
    active = [n for n in IB.BLOCKS if np.abs(IB.target(n, df, **{k: v[0] for k, v in IB.BLOCKS[n]["grid"].items()})).sum() > 0]
    assert len(active) >= len(IB.BLOCKS) - 1


def test_rth_gate_blocks_overnight_entries():
    df = synth(days=10)
    p = {k: v[0] for k, v in IB.BLOCKS["squeeze"]["grid"].items()}
    t = IB.target("squeeze", df, gate="rth", **p)
    tod = pd.to_datetime(df["timestamp"])
    m = tod.dt.hour * 60 + tod.dt.minute
    new = (t != 0) & (np.concatenate(([0], t[:-1])) != t)
    assert not (new & ((m < 570) | (m >= 960))).any()
