"""Frontier math: closed forms (Merton 1972), fixtures from O'Connell (2026) and identities that must hold exactly."""
import numpy as np
import pytest

from backend.app.core import frontier as fr

# O'Connell two-asset example: S&P 10%/15%, bonds 4%/5%, rho 0.05, rf 3%.
MU2 = np.array([0.10, 0.04])
COV2 = np.array([[0.15 ** 2, 0.05 * 0.15 * 0.05], [0.05 * 0.15 * 0.05, 0.05 ** 2]])

# Synthetic ES/NQ/GC-like annual excess returns (not real estimates).
MU3 = np.array([0.06, 0.08, 0.03])
VOL3 = np.array([0.16, 0.22, 0.15])
COR3 = np.array([[1, 0.9, 0.05], [0.9, 1, 0.02], [0.05, 0.02, 1]])
COV3 = COR3 * np.outer(VOL3, VOL3)


def test_oconnell_gmv_and_tangency():
    g = fr.gmv(COV2)
    assert g[0] == pytest.approx(0.087629, abs=1e-6)           # article: 9% / 91%
    t = fr.tangency(MU2, COV2, rf=0.03)
    assert t[0] == pytest.approx(0.462838, abs=1e-6)           # article: 46% / 54%
    s = fr._stats(t, MU2, COV2, 0.03)
    assert s["mu"] == pytest.approx(0.0677703, abs=1e-7)
    assert s["sigma"] == pytest.approx(0.0756819, abs=1e-7)    # article prints 7.5%, exact 7.57%
    assert s["sharpe"] == pytest.approx(0.49907, abs=1e-5)


def test_merton_constants_and_frontier_identities():
    k = fr.constants(MU3, COV3)
    g = fr.gmv(COV3)
    assert g @ COV3 @ g == pytest.approx(1 / k["C"], rel=1e-12)
    assert g @ MU3 == pytest.approx(k["A"] / k["C"], rel=1e-12)
    for target in (0.02, 0.05, 0.12):
        p = fr.frontier_point(MU3, COV3, target)
        assert p["w"].sum() == pytest.approx(1, abs=1e-12)
        assert p["w"] @ MU3 == pytest.approx(target, abs=1e-12)
        assert np.sqrt(p["w"] @ COV3 @ p["w"]) == pytest.approx(p["sigma"], rel=1e-12)
        # it is the minimum: any zero-sum, zero-return perturbation raises variance
        null = np.linalg.svd(np.vstack([np.ones(3), MU3]))[2][-1]
        for e in (1e-3, -1e-3):
            w2 = p["w"] + e * null
            assert w2 @ COV3 @ w2 > p["w"] @ COV3 @ p["w"]


def test_tangency_sharpe_squared():
    rf = 0.01
    k = fr.constants(MU3, COV3)
    s = fr._stats(fr.tangency(MU3, COV3, rf), MU3, COV3, rf)
    assert s["sharpe"] ** 2 == pytest.approx(k["B"] - 2 * rf * k["A"] + rf ** 2 * k["C"], rel=1e-10)


def test_long_only_max_sharpe_beats_every_long_only_grid_point():
    w = fr.long_only_max_sharpe(MU3, COV3, rf=0.0)
    assert (w >= -1e-12).all() and w.sum() == pytest.approx(1)
    best = fr._stats(w, MU3, COV3)["sharpe"]
    grid = [np.array([a, b, 1 - a - b]) for a in np.linspace(0, 1, 101) for b in np.linspace(0, 1, 101) if a + b <= 1]
    assert best >= max(fr._stats(x, MU3, COV3)["sharpe"] for x in grid) - 1e-9
    assert fr.long_only_max_sharpe(-np.abs(MU3), COV3) is None


def test_risk_parity_equal_contributions():
    w = fr._risk_parity(COV3)
    rc = w * (COV3 @ w)
    np.testing.assert_allclose(rc / rc.sum(), np.ones(3) / 3, atol=1e-10)


def test_min_trl_matches_bailey_lopez_de_prado_2012():
    """Sharpe ratio efficient frontier, App. A.3 example and Fig. 8: MinTRL with benchmark 0."""
    from backend.app.core.confidence import min_track_record
    assert min_track_record(0.5 / np.sqrt(252), 0, 3) / 252 == pytest.approx(10.83, abs=0.005)
    assert min_track_record(1.0 / np.sqrt(252), 0, 3) / 252 == pytest.approx(2.71, abs=0.005)
    assert min_track_record(0.7079, -0.2250, 2.9570) / 12 == pytest.approx(0.7152, abs=1e-3)   # Fig. 16 Max PSR
    assert min_track_record(0.8183, -1.4455, 7.0497) / 12 == pytest.approx(1.1593, abs=1e-3)   # Fig. 16 Max SR
