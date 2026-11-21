"""The numba fast path must give bit-identical results to the pure-Python engine, on every configuration."""
import json

import numpy as np
import pytest

from backend.app.core import fastpath
from backend.app.core.strategy_engine import StrategyEngine
from backend.tests.test_fuzz_invariants import _bars, _settings, _signals

pytestmark = pytest.mark.skipif(fastpath.fast_forward is None, reason="numba not installed")


def _intrabar(rng, df):
    pts, offs = [], [0]
    for o, h, l, c in zip(df.open, df.high, df.low, df.close):
        k = int(rng.integers(0, 9))
        if k:  # some bars have no finer path: the engine falls back to OHLC
            mid = list(rng.uniform(l, h, max(0, k - 2)))
            pts += [o] + mid + [h, l, c] if rng.random() < 0.5 else [o, l] + mid + [h, c]
        offs.append(len(pts))
    return np.asarray(pts, float), np.asarray(offs, np.int64)


def _run(settings, df, sig, intr, fast):
    engine = StrategyEngine(settings)
    engine.use_fast_path = fast
    out = engine.run(df, sig, intr)
    return out, engine


@pytest.mark.parametrize("min_run", [1, 16])  # 1: the kernel takes every bar it can, not only long quiet runs
@pytest.mark.parametrize("seed", range(300))
def test_fast_path_is_bit_identical(seed, min_run, monkeypatch):
    monkeypatch.setattr("backend.app.core.strategy_engine.FF_MIN_RUN", min_run)
    rng = np.random.default_rng(10_000 + seed)
    df = _bars(rng, int(rng.integers(50, 300)))
    s = _settings(rng)
    s.tick_size = float(rng.choice([0.01, 0.25, 1.0]))
    s.trailing_stop_pct = float(rng.choice([0.0, 0.0, 0.3, 1.5]))
    sig = _signals(rng, df, s)
    intr = _intrabar(rng, df) if rng.random() < 0.5 else None
    try:
        slow, _ = _run(s, df, sig, intr, fast=False)
    except ValueError:
        return
    fast, _ = _run(s, df, sig, intr, fast=True)
    for k in ("equity", "equity_low", "equity_high"):
        assert np.array_equal(fast[k], slow[k]), k
    for k in ("trades", "markers", "metrics"):
        assert json.dumps(fast[k], sort_keys=True, default=str) == json.dumps(slow[k], sort_keys=True, default=str), k


def test_fast_path_actually_runs():
    rng = np.random.default_rng(1)
    df = _bars(rng, 300)
    sig = np.ones(len(df))
    calls = []
    engine = StrategyEngine()
    orig = engine._fast_forward
    engine._fast_forward = lambda i, f: calls.append(i) or orig(i, f)
    out = engine.run(df, sig)
    assert calls and out["metrics"]["total_trades"] == 0 and out["metrics"]["open_trades"] == 1
