import numpy as np
import pandas as pd
import pytest

from backend.app.core import hypotheses as hp


def test_nw_ols_matches_ols_and_white_at_zero_lags():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000); y = 1 + 2 * x + rng.normal(size=2000) * (1 + np.abs(x))
    X = np.column_stack([np.ones(2000), x])
    r = hp.nw_ols(y, X, 0)
    assert r["b"] == pytest.approx(np.polyfit(x, y, 1)[::-1], rel=1e-10)
    e = y - X @ r["b"]; Xi = np.linalg.inv(X.T @ X)
    white = np.sqrt(np.diag(Xi @ (X.T * e ** 2) @ X @ Xi))
    assert r["se"] == pytest.approx(white, rel=1e-10)


def test_nw_inflates_se_under_autocorrelation():
    rng = np.random.default_rng(1)
    n = 5000; e = np.zeros(n); x = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.8 * e[t - 1] + rng.normal(); x[t] = 0.8 * x[t - 1] + rng.normal()
    X = np.column_stack([np.ones(n), x])
    assert hp.nw_ols(e, X, 20)["se"][1] > 1.5 * hp.nw_ols(e, X, 0)["se"][1]


def test_cluster_se_equals_white_with_singleton_clusters_up_to_dof():
    rng = np.random.default_rng(2)
    x = rng.normal(size=500); y = x + rng.normal(size=500)
    X = np.column_stack([np.ones(500), x])
    c = hp.cluster_ols(y, X, np.arange(500))
    w = hp.nw_ols(y, X, 0)
    assert c["se"] == pytest.approx(w["se"] * np.sqrt(500 / 499 * 499 / 498), rel=1e-10)


def test_holm():
    r = hp.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert r["a"]["p_holm"] == pytest.approx(0.03)
    assert r["c"]["p_holm"] == pytest.approx(0.06)
    assert r["b"]["p_holm"] == pytest.approx(0.06)           # monotone step-down
    assert r["a"]["reject"] and not r["c"]["reject"]


def test_stationary_bootstrap_shape_and_blocks():
    rng = np.random.default_rng(3)
    idx = hp.stationary_bootstrap_idx(1000, 20, 3, rng)
    assert idx.shape == (3, 1000) and idx.min() >= 0 and idx.max() < 1000
    runs = np.mean(np.diff(idx[0]) % 1000 == 1)               # share of steps that continue a block
    assert runs == pytest.approx(1 - 1 / 20, abs=0.03)


def test_cvar():
    x = np.arange(100.0) - 50
    assert hp.cvar(x, 0.05) == pytest.approx(np.mean(x[:5]))


def test_h1_detects_convexity_and_h3_detects_planted_momentum():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2005-01-03", periods=5000)
    es = pd.Series(rng.normal(0, 0.01, 5000), idx)
    mo = es.groupby(idx.to_period("M")).transform("sum")
    y = pd.Series(0.0, idx); first = idx.to_series().groupby(idx.to_period("M")).transform("min") == idx.to_series()
    y[first] = 2.0 * mo[first] ** 2                                    # convex payoff in monthly ES return
    y += rng.normal(0, 0.001, 5000)
    r = hp.h1_convexity(y, es)
    assert r["c"] > 0 and r["p"] < 0.01
    days = pd.bdate_range("2018-01-01", periods=1500)
    rf = rng.normal(0, 0.005, 1500)
    f = pd.DataFrame({"r_first": rf, "r_last": 0.1 * rf + rng.normal(0, 0.002, 1500), "high": (rng.random(1500) > .5) * 1.0}, index=days)
    out = hp.h3_intraday({"X": f, "Y": f.assign(r_last=0.1 * rf + rng.normal(0, 0.002, 1500))})
    assert out["pooled_b"] == pytest.approx(0.1, abs=0.02) and out["p_a"] < 0.001
    assert abs(out["inter_t"]) < 3                                     # no interaction planted
