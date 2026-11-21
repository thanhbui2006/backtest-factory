"""Optimize statistics against simulations with a known answer."""
import math

import numpy as np
import pytest

from backend.app.core.metrics import deflated_sharpe, effective_trials, expected_max_normal, spa_test

T, M = 600, 80


def _corr(kind):
    if kind == "clusters":  # 5 groups of near-identical trials
        lab = np.arange(M) % 5
        c = np.where(lab[:, None] == lab[None, :], 0.95, 0.0)
    elif kind == "equal":   # every trial shares one common factor
        c = np.full((M, M), 0.9)
    else:                   # a parameter line: neighbours alike, far cells not
        i = np.arange(M)
        c = 0.97 ** np.abs(i[:, None] - i[None, :])
    np.fill_diagonal(c, 1.0)
    return c


def _null(kind, rng):
    return rng.standard_normal((T, M)) @ np.linalg.cholesky(_corr(kind) + 1e-10 * np.eye(M)).T


@pytest.mark.parametrize("kind", ["clusters", "equal", "line"])
def test_expected_best_sharpe_of_correlated_noise_matches_simulation(kind):
    rng = np.random.default_rng(1)
    best = np.mean([(x.mean(0) / x.std(0)).max() for x in (_null(kind, rng) for _ in range(300))])
    est = np.mean([effective_trials(_null(kind, rng), M)["sr0_day"] for _ in range(10)])
    assert est == pytest.approx(best, rel=0.10)


def test_effective_trials_is_the_count_of_independent_trials_with_the_same_expected_best():
    rng = np.random.default_rng(2)
    e = effective_trials(_null("clusters", rng), M)
    assert 5 <= e["n_eff"] <= 20                      # 5 groups, not quite identical inside
    assert expected_max_normal(e["n_eff"]) / math.sqrt(T) == pytest.approx(e["sr0_day"], rel=1e-6)
    assert effective_trials(rng.standard_normal((T, M)), M)["n_eff"] > 0.8 * M


def test_trials_not_in_the_sample_scale_the_count():
    x = np.random.default_rng(3).standard_normal((T, M))
    assert effective_trials(x, 4 * M)["n_eff"] == pytest.approx(4 * effective_trials(x, M)["n_eff"], rel=1e-9)


def test_dsr_false_positive_rate_on_correlated_noise_stays_at_or_under_five_percent():
    rng = np.random.default_rng(4)
    hits = []
    for _ in range(300):
        x = _null("equal", rng)
        sr = x.mean(0) / x.std(0)
        e = effective_trials(x, M, sims=1000)
        hits.append(deflated_sharpe(float(sr.max()), sr, T, 0.0, 3.0, sr0=e["sr0_day"]) > 0.95)
    assert np.mean(hits) <= 0.07


def test_spa_is_studentized_so_noisy_losers_do_not_hide_a_steady_winner():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 5.0, (500, 50))                 # 49 wild models with no edge
    x[:, 0] = rng.normal(0.1, 0.5, 500)               # one steady model: t about 4.5
    r = spa_test(x, reps=1000)
    assert r["p_spa"] < 0.05 < r["p_rc"]
    assert r["best_t"] == 0


def test_spa_ignores_models_that_never_trade():
    rng = np.random.default_rng(6)
    x = rng.normal(0, 1, (300, 6))
    x[:, 2] = 0.0
    assert 0.0 <= spa_test(x, reps=300)["p_spa"] <= 1.0


def test_robust_cell_is_the_middle_of_a_plateau_not_a_lone_spike():
    from backend.app.core.optimizer import robust_cell
    score = np.full((7, 7), -1.0)
    score[1:4, 1:4] = 1.0          # a 3 x 3 plateau, centre (2, 2)
    score[5, 5] = 3.0              # one cell far above its losing neighbours
    idx, mean = robust_cell(score)
    assert idx == (2, 2) and mean == pytest.approx(1.0)
    assert np.unravel_index(score.argmax(), score.shape) == (5, 5)


def test_robust_cell_treats_cells_without_enough_trades_as_the_worst():
    from backend.app.core.optimizer import robust_cell
    score = np.array([[5.0, -np.inf, -np.inf], [-1.0, 1.0, 1.0], [1.0, 1.2, 1.0]])
    assert robust_cell(score)[0] == (2, 2)   # the 5 sits among cells that did not qualify (counted as -1)
    assert robust_cell(np.full((2, 2), -np.inf)) is None


def test_grid_reports_the_best_cells_sharpe_net_of_the_luck_of_the_search():
    from backend.app.core.optimizer import optimize
    from backend.app.core.strategy_engine import StrategySettings
    from backend.app.core.templates import SMA_CROSS
    g = optimize(("BTC_USDT_1h.csv", "raw", None, None), SMA_CROSS, StrategySettings(direction="long_short"),
                 {"fast_period": {"start": 5, "stop": 30, "step": 5}}, min_trades=1, workers=2, fitness="sharpe_ratio")
    luck = g["best"]["luck"]
    assert luck["sharpe_daily"] - g["effective_trials"]["sr0_ann"] == pytest.approx(luck["sharpe_net_of_luck"], abs=0.006)
    assert luck["sharpe_net_of_luck"] < luck["sharpe_daily"]


def test_effective_trials_annualises_with_observed_trade_days():
    import math
    from backend.app.core.metrics import effective_trials, trade_days_per_year
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 10))
    a, b = effective_trials(x, 10, days_per_year=252.0), effective_trials(x, 10, days_per_year=365.0)
    assert a["sr0_day"] == b["sr0_day"] and b["sr0_ann"] == pytest.approx(a["sr0_day"] * math.sqrt(365.0))
    days = np.repeat(np.arange(366), 2)  # crypto: one trade day per calendar day over one year
    unix = np.repeat(np.arange(366) * 86400, 2).astype(float)
    assert trade_days_per_year(days, unix) == pytest.approx(365.25)
