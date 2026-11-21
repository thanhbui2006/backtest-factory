"""Overfitting statistics against their published definitions."""
import math

import numpy as np
import pytest

from backend.app.core.metrics import deflated_sharpe, effective_trials, pbo_cscv
from backend.app.core.optimizer import optimize, stop_target_grid
from backend.app.core.strategy_engine import StrategySettings
from backend.app.core.templates import SMA_CROSS


@pytest.mark.parametrize("n,skew,kurt,expected", [(100, -3, 10, 0.9004), (46, -3, 10, 0.9505), (88, 0, 3, 0.9505)])
def test_dsr_reproduces_the_paper_examples(n, skew, kurt, expected):
    """Bailey & Lopez de Prado (2014): annual SR 2.5 over 1250 daily obs, annual variance of trial SRs 0.5."""
    v = 0.5 / 250
    trials = np.random.default_rng(0).normal(0, 1, n)
    trials = (trials - trials.mean()) / trials.std(ddof=1) * math.sqrt(v)
    assert round(deflated_sharpe(2.5 / math.sqrt(250), trials, 1250, skew, kurt), 4) == expected


def test_dsr_with_fewer_effective_trials_is_higher():
    trials = np.random.default_rng(1).normal(0, 0.05, 500)
    assert deflated_sharpe(0.1, trials, 1000, 0, 3, n_trials=20) > deflated_sharpe(0.1, trials, 1000, 0, 3)


def test_pbo_is_about_one_half_on_noise_and_near_zero_with_a_real_edge():
    noise = [pbo_cscv(np.random.default_rng(k).normal(0, 1, (320, 40)), s=10)["pbo"] for k in range(12)]
    assert 0.35 < np.mean(noise) < 0.65
    x = np.random.default_rng(99).normal(0, 1, (320, 40))
    x[:, 3] += 0.4
    assert pbo_cscv(x, s=10)["pbo"] < 0.05


def test_effective_trials_interpolates_between_one_and_m():
    rng = np.random.default_rng(2)
    base = rng.normal(0, 1, (500, 1))
    assert effective_trials(base + 0.05 * rng.normal(0, 1, (500, 30)), 30)["n_eff"] < 3
    assert effective_trials(rng.normal(0, 1, (500, 30)), 30)["n_eff"] > 24  # the expected-max formula is approximate


def test_grid_and_stop_target_report_overfitting_stats():
    ds = ("BTC_USDT_1h.csv", "raw", None, None)
    g = optimize(ds, SMA_CROSS, StrategySettings(), {"fast_period": {"start": 5, "stop": 30, "step": 5}},
                 min_trades=1, workers=2)
    assert 0 <= g["pbo"]["pbo"] <= 1 and 1 <= g["effective_trials"]["n_eff"] <= g["combinations"]
    st = stop_target_grid(ds, SMA_CROSS, StrategySettings(direction="long_short"), [0, 1, 2], [0, 2, 4], workers=2)
    assert st["pbo"] is not None and all("dsr_pct" in c for c in st["cells"])


def test_spa_has_correct_size_and_finds_a_real_edge():
    from backend.app.core.metrics import spa_test
    rej = [spa_test(np.random.default_rng(s).normal(0, 1, (300, 20)), reps=400, seed=s)["p_spa"] < 0.05 for s in range(120)]
    assert np.mean(rej) <= 0.09  # nominal 5%; bootstrap noise allowance
    x = np.random.default_rng(7).normal(0, 1, (400, 201))
    x[:, 1:] -= 0.5
    x[:, 0] += 0.2
    r = spa_test(x, reps=2000)
    assert r["p_spa"] < 0.05 and r["best"] == 0
    assert r["p_rc"] < 0.05


def test_trial_registry_accumulates_across_tools_and_ignores_tuned_values():
    from backend.app.core import trials
    ds = ("BTC_USDT_1h.csv", "raw", None, None)
    a = trials.record(SMA_CROSS, ds, "grid", 25)
    tuned = SMA_CROSS.replace("fast_period=20", "fast_period=15").replace(
        '    close = df["close"]', '    exits(stop=3, target=8, basis="price")\n    close = df["close"]')
    b = trials.record(tuned, ds, "stop/target", 36)  # "Use" changed defaults and exits(): same search
    assert b["key"] == a["key"] and b["total"] == 61 and b["by_tool"] == {"grid": 25, "stop/target": 36}
    assert trials.record(SMA_CROSS, ("ETH_USDT_1h.csv", "raw", None, None), "grid", 5)["total"] == 5
    trials.reset(SMA_CROSS, ds)
    assert trials.record(SMA_CROSS, ds, "grid", 1)["total"] == 1
