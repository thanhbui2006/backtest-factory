"""GJR-GARCH(1,1) QMLE and filtered historical simulation (Barone-Adesi, Giannopoulos & Vosper 1999)."""
import numpy as np
import pytest

from backend.app.core import garch as G


def _simulate(n, mu, omega, alpha, gamma, beta, seed=0, t_df=None):
    rng = np.random.default_rng(seed)
    z = rng.standard_t(t_df, n) / np.sqrt(t_df / (t_df - 2)) if t_df else rng.standard_normal(n)
    r = np.empty(n)
    s2 = omega / (1 - alpha - beta - gamma / 2)
    e_prev = 0.0
    for i in range(n):
        if i:
            s2 = omega + (alpha + gamma * (e_prev < 0)) * e_prev ** 2 + beta * s2
        e_prev = np.sqrt(s2) * z[i]
        r[i] = mu + e_prev
    return r


def test_qmle_recovers_gjr_parameters():
    r = _simulate(20000, 0.0002, 2e-6, 0.05, 0.08, 0.88, seed=1)
    f = G.fit_gjr(r)
    assert f["alpha"] == pytest.approx(0.05, abs=0.02)
    assert f["gamma"] == pytest.approx(0.08, abs=0.03)
    assert f["beta"] == pytest.approx(0.88, abs=0.03)
    assert f["persistence"] < 1 and f["converged"]


def test_standardized_residuals_unit_variance():
    r = _simulate(8000, 0.0, 1e-6, 0.06, 0.04, 0.9, seed=2, t_df=5)
    f = G.fit_gjr(r)
    z = np.asarray(f["z"])
    assert z.mean() == pytest.approx(0.0, abs=0.05) and z.std() == pytest.approx(1.0, abs=0.05)


def test_fhs_keeps_volatility_clustering_and_tails():
    r = _simulate(6000, 0.0, 1e-6, 0.08, 0.05, 0.88, seed=3, t_df=5)
    f = G.fit_gjr(r)
    sim = G.simulate_fhs(f, len(r), np.random.default_rng(0))
    acf = lambda x: np.corrcoef(np.abs(x[1:]), np.abs(x[:-1]))[0, 1]
    assert acf(sim) > 0.1 and acf(r) > 0.1  # |r| clusters in both
    kurt = lambda x: np.mean(((x - x.mean()) / x.std()) ** 4)
    assert kurt(sim) > 4  # fat tails survive (a Normal has 3)
    iid = np.random.default_rng(0).permutation(r)
    assert acf(iid) < 0.05  # what a plain shuffle would give


def test_monte_carlo_method_registered():
    from backend.app.core.monte_carlo import PRICE_METHODS, synthetic_closes
    assert "garch_fhs" in PRICE_METHODS
    closes = 100 * np.exp(np.cumsum(_simulate(3000, 0.0001, 1e-6, 0.06, 0.05, 0.9, seed=4)))
    path = synthetic_closes("garch_fhs", closes, np.random.default_rng(0))
    assert len(path) == len(closes) and path[0] == closes[0] and np.all(path > 0)
