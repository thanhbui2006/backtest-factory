import math

import numpy as np
import pandas as pd
import pytest

from backend.app.core import estimators as es
from backend.app.core import multitest as mt


def _bm_bars(n_bars=4000, steps=400, sigma=1.0, seed=0, gap_sigma=0.0):
    """Arithmetic Brownian motion sampled finely inside each bar: variance sigma^2 per bar."""
    rng = np.random.default_rng(seed)
    o = np.empty(n_bars); h = np.empty(n_bars); l = np.empty(n_bars); c = np.empty(n_bars)
    p = 0.0
    for i in range(n_bars):
        p += rng.normal(0, gap_sigma)
        path = p + np.cumsum(np.r_[0.0, rng.normal(0, sigma / math.sqrt(steps), steps)])
        o[i], h[i], l[i], c[i] = path[0], path.max(), path.min(), path[-1]
        p = path[-1]
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c})


def test_range_estimators_unbiased_and_more_efficient_than_close_to_close():
    df = _bm_bars(n_bars=2000, steps=5000)
    cc = (df["close"] - df["open"]) ** 2
    pk, gk = es.parkinson(df["high"], df["low"]), es.garman_klass(df["open"], df["high"], df["low"], df["close"])
    rs = es.rogers_satchell(df["open"], df["high"], df["low"], df["close"])
    # the range of a finely sampled path (5000 steps) is within ~2% of the continuous one
    for v in (pk, gk, rs):
        assert np.mean(v) == pytest.approx(1.0, rel=0.05)
    coarse = _bm_bars(n_bars=2000, steps=50, seed=9)                      # coarse sampling shortens the range: biased low
    assert np.mean(es.parkinson(coarse["high"], coarse["low"])) < 0.9
    assert np.mean(cc) == pytest.approx(1.0, rel=0.06)
    # efficiency = var(close-to-close) / var(estimator): Parkinson ~5.2, Garman-Klass ~7.4 in theory
    assert np.var(cc) / np.var(pk) > 4.0 and np.var(cc) / np.var(gk) > 6.0


def test_yang_zhang_handles_overnight_gaps():
    df = _bm_bars(n_bars=3000, steps=3000, gap_sigma=0.5, seed=1)                      # true per-bar variance 1 + 0.25
    yz = es.yang_zhang(df, n=21).dropna()
    assert yz.mean() == pytest.approx(1.25, rel=0.06)
    assert np.mean(es.parkinson(df["high"], df["low"])) == pytest.approx(1.0, rel=0.06)   # range alone misses gaps
    assert yz.mean() > 1.15
    assert 0.34 / (1.34 + 22 / 20) == pytest.approx(0.139344, abs=1e-6)


def test_variance_ratio_iid_ar1_and_size():
    rng = np.random.default_rng(3)
    e = rng.normal(size=20000)
    ar = np.empty_like(e); ar[0] = e[0]
    for t in range(1, len(e)):
        ar[t] = 0.1 * ar[t - 1] + e[t]
    assert es.variance_ratio(e, 2)["vr"] == pytest.approx(1.0, abs=0.03)
    assert es.variance_ratio(ar, 2)["vr"] == pytest.approx(1.1, abs=0.03)          # VR(2) = 1 + rho_1
    assert es.variance_ratio(ar, 5)["vr"] == pytest.approx(1 + 2 * sum((1 - j / 5) * 0.1 ** j for j in range(1, 5)), abs=0.04)
    rej = np.mean([es.variance_ratio(rng.standard_t(4, 1000), 5)["p"] < 0.05 for _ in range(300)])
    assert 0.02 <= rej <= 0.09                                              # robust z keeps size under fat tails


def test_drawdown_formulas_against_simulation():
    rng = np.random.default_rng(5)
    k = 40                                                                   # 40 sub-steps a day: near-continuous path
    paths = np.cumsum(rng.normal(0, 0.01 / math.sqrt(k), (3000, 252 * k)), axis=1)
    paths = np.concatenate([np.zeros((3000, 1)), paths], axis=1)
    mdd = (np.maximum.accumulate(paths, axis=1) - paths).max(axis=1)
    assert es.expected_mdd_driftless(0.01, 252) == pytest.approx(0.19896, abs=1e-5)
    assert mdd.mean() == pytest.approx(es.expected_mdd_driftless(0.01, 252), rel=0.04)
    assert es.kelly_drawdown_prob(0.5, 1.0) == pytest.approx(0.5) and es.kelly_drawdown_prob(0.5, 0.5) == pytest.approx(0.125)


def test_fdr_and_holm_hand_example():
    p = [0.005, 0.011, 0.020, 0.040, 0.300]
    rej = lambda adj: sum(x <= 0.05 for x in adj)
    assert rej(mt.bh(p)) == 4 and rej(mt.by(p)) == 0 and rej(mt.holm(p)) == 2
