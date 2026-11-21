"""Prewhitened quadratic-spectral HAC (Andrews 1991; Andrews & Monahan 1992), as Ledoit & Wolf (2008) prefer."""
import math

import numpy as np
import pytest

from backend.app.core import multitest as M


def test_qs_kernel_values():
    assert M.qs_kernel(0.0) == 1.0
    a = 6 * math.pi / 5
    assert M.qs_kernel(1.0) == pytest.approx(25 / (12 * math.pi ** 2) * (math.sin(a) / a - math.cos(a)))
    assert M.qs_kernel(1.0) == pytest.approx(0.1379, abs=1e-4)


def _ar1(rho, n, seed):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / math.sqrt(1 - rho ** 2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6])
def test_long_run_variance_of_ar1(rho):
    # spectral density at 0 of AR(1) with unit innovations: 1 / (1 - rho)^2
    est = np.mean([M.hac_qs(_ar1(rho, 4000, s)[:, None])[0, 0] for s in range(20)])
    assert est == pytest.approx(1 / (1 - rho) ** 2, rel=0.08)


def test_multivariate_is_symmetric_psd():
    rng = np.random.default_rng(1)
    u = rng.standard_normal((1500, 4)) @ rng.standard_normal((4, 4))
    s = M.hac_qs(u)
    assert np.allclose(s, s.T) and np.min(np.linalg.eigvalsh(s)) > 0


def test_ledoit_wolf_reports_kernel():
    rng = np.random.default_rng(2)
    out = M.ledoit_wolf(rng.standard_normal(500), rng.standard_normal(500), reps=50)
    assert out["kernel"] == "quadratic-spectral, VAR(1) prewhitened" and out["bandwidth"] > 0
