"""Deflated Sharpe ratio and the optimizer's 3D surface data."""
import math

import numpy as np

from backend.app.core.metrics import deflated_sharpe
from backend.app.core.optimizer import optimize
from backend.app.core.strategy_engine import StrategySettings
from backend.app.core.templates import SMA_CROSS


def test_dsr_is_one_half_when_the_sharpe_equals_the_expected_max_of_noise():
    from statistics import NormalDist
    trials = np.random.default_rng(0).normal(0, 0.05, 100)
    n = len(trials)
    g = 0.5772156649015329
    inv = NormalDist().inv_cdf
    sr0 = trials.std(ddof=1) * ((1 - g) * inv(1 - 1 / n) + g * inv(1 - 1 / (n * math.e)))
    assert abs(deflated_sharpe(sr0, trials, 500, 0.0, 3.0) - 0.5) < 1e-9


def test_more_trials_deflate_the_same_sharpe_more():
    rng = np.random.default_rng(1)
    few, many = rng.normal(0, 0.05, 10), rng.normal(0, 0.05, 10000)
    many = many / many.std(ddof=1) * few.std(ddof=1)  # same dispersion, only N differs
    a = deflated_sharpe(0.1, few, 1000, 0.0, 3.0)
    b = deflated_sharpe(0.1, many, 1000, 0.0, 3.0)
    assert 0 <= b < a <= 1


def test_dsr_needs_two_trials():
    assert deflated_sharpe(0.1, [0.1], 1000, 0.0, 3.0) is None


def test_grid_returns_one_surface_row_per_evaluated_combination_with_dsr():
    ranges = {"fast_period": {"start": 5, "stop": 25, "step": 5}, "slow_period": {"start": 30, "stop": 60, "step": 10}}
    res = optimize(("BTC_USDT_1h.csv", "raw", None, None), SMA_CROSS, StrategySettings(), ranges, min_trades=1,
                   holdout_pct=0, workers=2)
    s = res["surface"]
    assert s["params"] == ["fast_period", "slow_period"]
    assert len(s["rows"]) == res["combinations"] - res["errors"] == 20
    width = len(s["params"]) + len(s["metrics"]) + 1
    assert all(len(r) == width for r in s["rows"])
    # surface rows carry the same numbers as the ranked table
    by_params = {(r[0], r[1]): r for r in s["rows"]}
    for row in res["results"]:
        sr = by_params[(row["params"]["fast_period"], row["params"]["slow_period"])]
        assert sr[2] == row["metrics"]["net_profit"] and sr[3] == row["metrics"]["sharpe_ratio"]
        assert row["dsr_pct"] is None or 0 <= row["dsr_pct"] <= 100
