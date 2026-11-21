"""Holm (1979), Benjamini-Hochberg (1995), Benjamini-Yekutieli (2001) adjusted p-values; Romano-Wolf (2005) StepM;
Ledoit-Wolf (2008) Sharpe difference test."""
import math

import numpy as np
import pytest

from backend.app.core import multitest as M


# ---------------------------------------------------------------- adjusted p-values, hand cases
P = [0.01, 0.04, 0.03, 0.005]


def test_holm_hand_case():
    # sorted 0.005, 0.01, 0.03, 0.04 -> 4x, 3x, 2x, 1x with running max: 0.02, 0.03, 0.06, 0.06
    assert M.holm(P) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_bh_hand_case():
    # sorted p_(i) m / i: 0.02, 0.02, 0.04, 0.04; running min from the top
    assert M.bh(P) == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_by_is_bh_times_harmonic_sum():
    c = sum(1 / k for k in range(1, 5))
    assert M.by(P) == pytest.approx([min(1, v * c) for v in M.bh(P)])


def test_adjusted_never_below_raw_and_capped():
    rng = np.random.default_rng(0)
    p = rng.random(50)
    for f in (M.holm, M.bh, M.by):
        a = np.array(f(p))
        assert np.all(a >= p - 1e-12) and np.all(a <= 1)


# ---------------------------------------------------------------- StepM
def test_stepm_controls_fwer_on_noise():
    rng = np.random.default_rng(1)
    false = 0
    runs = 150
    for _ in range(runs):
        d = rng.standard_normal((250, 20)) + rng.standard_normal((250, 1))  # correlated, no edge
        false += len(M.stepm(d, reps=300, seed=int(rng.integers(1e9)))["rejected"]) > 0
    assert false / runs <= 0.09  # nominal 5%


def test_stepm_finds_real_winners_stepwise():
    rng = np.random.default_rng(2)
    d = rng.standard_normal((500, 10))
    d[:, 0] += 0.4
    d[:, 1] += 0.25
    out = M.stepm(d, reps=500, seed=0)
    assert {0, 1} <= set(out["rejected"])
    assert not set(out["rejected"]) & set(range(3, 10))
    assert out["steps"] >= 1


# ---------------------------------------------------------------- Ledoit-Wolf
def test_lw_delta_and_hac_se_match_delta_method():
    rng = np.random.default_rng(3)
    a = rng.normal(0.05, 1.0, 2000)
    b = 0.5 * a + rng.normal(0.0, 1.0, 2000)
    out = M.ledoit_wolf(a, b, reps=200, seed=0)
    sa, sb = a.mean() / a.std(), b.mean() / b.std()
    assert out["delta"] == pytest.approx(sa - sb, abs=1e-12)
    # i.i.d. data: the HAC standard error is close to the simulated sd of the difference
    sims = []
    for _ in range(400):
        x = rng.normal(0.05, 1.0, 2000)
        y = 0.5 * x + rng.normal(0.0, 1.0, 2000)
        sims.append(x.mean() / x.std() - y.mean() / y.std())
    assert out["se_hac"] == pytest.approx(np.std(sims), rel=0.15)


def test_lw_size_under_null():
    rng = np.random.default_rng(4)
    rej = 0
    n = 120
    for _ in range(n):
        x = rng.standard_normal((600, 2)) @ np.array([[1, 0.6], [0, 0.8]])
        rej += M.ledoit_wolf(x[:, 0], x[:, 1], reps=200, seed=int(rng.integers(1e9)))["p_boot"] < 0.05
    assert rej / n <= 0.10


def test_lw_detects_a_real_difference():
    rng = np.random.default_rng(5)
    a = rng.normal(0.15, 1, 1500)
    b = rng.normal(0.0, 1, 1500)
    out = M.ledoit_wolf(a, b, reps=300, seed=0)
    assert out["p_boot"] < 0.01 and out["p_hac"] < 0.01


def test_runs_sharpe_difference_aligns_days():
    from backend.app.core.runs import sharpe_difference
    rng = np.random.default_rng(6)
    days = list(range(20200101, 20200101 + 400))
    ea = 1e5 * np.cumprod(1 + rng.normal(0.002, 0.01, 400))
    eb = 1e5 * np.cumprod(1 + rng.normal(0.0, 0.01, 400))
    out = sharpe_difference({"days": days, "equity": ea.tolist()}, 1e5,
                            {"days": days[50:], "equity": eb[50:].tolist()}, 1e5)
    assert out["common_days"] == 350 and out["delta"] > 0
    assert sharpe_difference({"days": days[:10], "equity": ea[:10].tolist()}, 1e5,
                             {"days": days[:10], "equity": eb[:10].tolist()}, 1e5) is None
