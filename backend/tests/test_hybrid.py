import numpy as np
import pandas as pd
import pytest

from backend.app.core import hybrid as hy


def test_ledoit_wolf_matches_paper_definitions_term_by_term():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 5)) @ rng.normal(size=(5, 5))
    s_star, w = hy.ledoit_wolf(x)
    xc = x - x.mean(0); n, p = xc.shape
    S = xc.T @ xc / n
    norm2 = lambda a: np.trace(a @ a.T) / p          # Definition 1 with f(p) = 1/p
    m = np.trace(S) / p                              # Lemma 3.2: <S, I>
    d2 = norm2(S - m * np.eye(p))                    # Lemma 3.3
    bbar = sum(norm2(np.outer(r, r) - S) for r in xc) / n ** 2
    b2 = min(bbar, d2); a2 = d2 - b2                 # Lemmas 3.4, 3.5
    np.testing.assert_allclose(s_star, b2 / d2 * m * np.eye(p) + a2 / d2 * S, rtol=1e-12)
    assert 0 <= w <= 1


def test_ledoit_wolf_limits():
    rng = np.random.default_rng(1)
    big = rng.normal(size=(20000, 3)) * [1, 2, 3]
    assert hy.ledoit_wolf(big)[1] < 0.01                    # lots of data: trust the sample covariance
    small = rng.normal(size=(6, 10))
    assert hy.ledoit_wolf(small)[1] > 0.5                    # p > n, true cov = I: shrink hard


def test_erc_equal_risk_contributions():
    c = np.array([[0.04, 0.03, 0.0], [0.03, 0.09, -0.01], [0.0, -0.01, 0.02]])
    w = hy.erc(c)
    rc = w * (c @ w)
    np.testing.assert_allclose(rc / rc.sum(), [1 / 3] * 3, atol=1e-10)


def test_qlike_and_dm():
    v = np.array([1.0, 2.0, 0.5])
    assert np.allclose(hy.qlike(v, v), 0)
    assert (hy.qlike(v, v * 1.3) > 0).all() and (hy.qlike(v, v / 1.3) > 0).all()
    rng = np.random.default_rng(2)
    a, b = rng.normal(1, 1, 3000), rng.normal(1, 1, 3000)
    r = hy.diebold_mariano(a - 0.2, b, lags=5)
    assert r["t"] < -3 and r["p"] < 0.01
    assert hy.diebold_mariano(a, b, 5)["t"] == pytest.approx(-hy.diebold_mariano(b, a, 5)["t"])


def _synthetic(n=2600, seed=3):
    idx = pd.bdate_range("2012-01-02", periods=n)
    rng = np.random.default_rng(seed)
    out = {}
    for k, (pv, tick) in {"AA": (50.0, 0.25), "BB": (100.0, 0.1)}.items():
        vol = np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.1) * 10
        dp = rng.normal(0.02, 1, n) * vol
        out[k] = {"close": pd.Series(3000 + np.cumsum(dp), idx), "rv": pd.Series(np.abs(vol * 0.8), idx),
                  "point_value": pv, "tick": tick}
    return out


def test_har_vol_has_no_lookahead():
    a = _synthetic()["AA"]
    dp = a["close"].diff()
    me = hy.month_ends(a["close"].index)
    f1 = hy.har_vol(a["rv"], dp, me)
    rv2 = a["rv"].copy(); rv2.iloc[2000:] *= 5
    dp2 = dp.copy(); dp2.iloc[2000:] *= 5
    f2 = hy.har_vol(rv2, dp2, me)
    pd.testing.assert_series_equal(f1.iloc[:2000], f2.iloc[:2000])
    # Hansen-Lunde scale: rv is 0.8 x the true daily sd, so the scaled forecast tracks the true vol, not 0.8 x
    true = (a["rv"] / 0.8 * np.sqrt(hy.ANNUAL)).reindex(f1.dropna().index)
    assert np.median(f1.dropna() / true) == pytest.approx(1.0, abs=0.1)


def test_grid_no_lookahead_and_costs():
    assets = _synthetic()
    g1 = hy.run_grid(assets)
    a2 = {k: dict(v) for k, v in assets.items()}
    for k in a2:
        c = a2[k]["close"].copy(); c.iloc[2200:] += 500; a2[k]["close"] = c
    g2 = hy.run_grid(a2)
    cut = assets["AA"]["close"].index[2199]
    for name in g1["pnl"]:
        pd.testing.assert_series_equal(g1["pnl"][name].loc[:cut], g2["pnl"][name].loc[:cut])
    assert len(g1["pnl"]) == 8
    assert all(v["cost_per_year"] > 0 for v in g1["variants"])
    # all variants start on the same day, so PBO compares like with like
    assert len({p.index[0] for p in g1["pnl"].values()}) == 1
