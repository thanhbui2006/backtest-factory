"""Upgrade round 3: Politis-White block length, Lo (2002) Sharpe annualisation, OLS-CUSUM break test, MinBTL,
day-block bootstrap in the prop-firm simulation, break-aware live forecast."""
import math

import numpy as np
import pytest
from scipy.stats import kstwobign

from backend.app.core import timeseries as TS


def _ar1(rho, n, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


# ---------------------------------------------------------------- Politis-White
def _pw_theory(rho, n):
    """Optimal stationary-bootstrap block for AR(1) from the true autocovariances R(k) = g0 rho^|k|:
    G = sum |k| R(k) = 2 g0 rho / (1 - rho)^2, g(0) = sum R(k) = g0 (1 + rho) / (1 - rho), D = 2 g(0)^2."""
    g0 = 1.0 / (1 - rho ** 2)
    G = 2 * g0 * rho / (1 - rho) ** 2
    g = g0 * (1 + rho) / (1 - rho)
    return (2 * G ** 2 / (2 * g ** 2)) ** (1 / 3) * n ** (1 / 3)


@pytest.mark.parametrize("rho", [0.3, 0.6])
def test_politis_white_matches_ar1_theory(rho):
    n = 20000
    b = TS.optimal_block(_ar1(rho, n, seed=1))
    assert b == pytest.approx(_pw_theory(rho, n), rel=0.3)


def test_politis_white_small_for_independent_days():
    x = np.random.default_rng(2).standard_normal(2000)
    assert TS.optimal_block(x) < 3.0
    assert TS.optimal_block(np.zeros(50)) == 1.0


# ---------------------------------------------------------------- Lo (2002)
def test_lo_eta_identity_without_autocorrelation():
    assert TS.lo_eta(252, [0.0] * 251) == pytest.approx(math.sqrt(252))


def test_lo_eta_formula_and_direction():
    rho = [0.1] + [0.0] * 250
    q = 252
    assert TS.lo_eta(q, rho) == pytest.approx(q / math.sqrt(q + 2 * (q - 1) * 0.1))
    assert TS.lo_eta(q, rho) < math.sqrt(q)  # positive autocorrelation: sqrt(q) overstates the annual Sharpe


def test_lo_annual_sharpe_matches_simulated_annual_sums():
    # AR(1) daily P&L with a drift: the Sharpe of 252-day sums vs eta(252) x daily Sharpe
    x = _ar1(0.3, 252 * 400, seed=3) + 0.2
    daily = x.mean() / x.std()
    annual = x.reshape(400, 252).sum(axis=1)
    out = TS.sharpe_annualised(x, 252)
    assert out["sharpe_lo"] == pytest.approx(annual.mean() / annual.std(), rel=0.12)
    assert out["sharpe_sqrt"] == pytest.approx(daily * math.sqrt(252))


# ---------------------------------------------------------------- CUSUM
def test_cusum_null_size_and_break_location():
    rng = np.random.default_rng(4)
    rej = np.mean([TS.cusum_break(rng.standard_normal(500))["p_value"] < 0.05 for _ in range(400)])
    assert 0.01 <= rej <= 0.09  # nominal 5%
    x = np.concatenate((rng.normal(0.5, 1, 300), rng.normal(-0.2, 1, 300)))
    out = TS.cusum_break(x)
    assert out["p_value"] < 0.01 and 250 <= out["break_index"] <= 350
    assert out["mean_before"] > out["mean_after"]


def test_cusum_p_value_is_kolmogorov():
    out = TS.cusum_break(np.random.default_rng(5).standard_normal(300))
    assert out["p_value"] == pytest.approx(float(kstwobign.sf(out["stat"])), abs=1e-4)  # stat is shown rounded


# ---------------------------------------------------------------- MinBTL
def test_min_backtest_length():
    from backend.app.core.metrics import expected_max_normal
    assert TS.min_backtest_years(1000, 1.0) == pytest.approx(expected_max_normal(1000) ** 2)
    assert TS.min_backtest_years(1, 1.0) == 0.0
    assert TS.min_backtest_years(45, 1.0) == pytest.approx(expected_max_normal(45) ** 2)


# ---------------------------------------------------------------- wired in
def test_forecast_uses_pw_block_and_flags_a_break():
    from backend.app.core.forecast import live_forecast
    rng = np.random.default_rng(6)
    x = np.concatenate((rng.normal(40, 200, 500), rng.normal(-5, 200, 300)))  # edge gone after day 500
    fc = live_forecast(x, 1.0, sims=1000)
    assert fc["block"] == pytest.approx(TS.optimal_block(x - x.mean() * 0), rel=1e-6)
    assert fc["break"]["p_value"] < 0.05 and 400 <= fc["break"]["break_index"] <= 600
    post = fc["post_break"]
    assert post["history_days"] == 800 - fc["break"]["break_index"]
    assert post["pnl"]["p50"] < fc["pnl"]["p50"]  # the post-break view is the gloomier one here
    calm = live_forecast(rng.normal(20, 200, 800), 1.0, sims=500)
    assert calm["post_break"] is None


def test_confidence_reports_lo_sharpe_and_cusum():
    from backend.app.core.confidence import confidence_report
    import pandas as pd
    r = _ar1(0.25, 800, seed=7) * 0.01 + 0.004  # positive Sharpe: then eta < sqrt(q) shrinks it
    days = pd.bdate_range("2020-01-01", periods=800).strftime("%Y%m%d").astype(int).to_numpy()
    out = confidence_report(r, days, reps=200)
    assert out["sharpe_lo"] < out["sharpe"]  # positive autocorrelation: sqrt(252) overstates
    assert out["edge_break"]["n"] == 800 and out["block"] > 1


def test_prop_firm_keeps_losing_streaks():
    from backend.app.core.prop_firm import day_block_paths
    rng = np.random.default_rng(8)
    daily = np.repeat(rng.choice([-1.0, 1.0], 100), 10)  # runs of 10 equal days
    picks = day_block_paths(daily, sims=400, length=200, seed=0)
    seq = daily[picks]
    same = np.mean(seq[:, 1:] == seq[:, :-1])
    assert same > 0.75  # an independent draw gives ~0.5
