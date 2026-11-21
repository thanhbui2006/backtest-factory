import numpy as np
import pandas as pd
import pytest

from backend.app.core import analytics_ml as am


def _days(n):
    return [int(d.strftime("%Y%m%d")) for d in pd.bdate_range("2015-01-01", periods=n)]


def test_attribution_and_timing_recover_planted_values():
    rng = np.random.default_rng(0)
    n = 2000
    db = rng.normal(0, 10, n)
    bc = 3000 + np.cumsum(db)
    b = np.r_[np.nan, np.diff(bc) / bc[:-1]]
    r = 0.0002 + 0.5 * np.nan_to_num(b) + 30 * np.nan_to_num(b) ** 2 + rng.normal(0, 0.002, n)   # beta .5, convex
    eq = 1e5 * np.cumprod(1 + np.r_[0, r[1:]])
    out = am.analytics_ml(_days(n), eq, bc)
    a = out["attribution"]
    assert a["beta"] == pytest.approx(0.5, abs=0.05) and a["timing_gamma"] > 0 and a["timing_t"] > 3


def test_flat_days_do_not_leak_into_the_classifiers():
    """Flat days follow big market moves (perfectly predictable); gains on invested days are pure noise.
    Classifying every day would reach a high AUC by spotting flat days; on invested days only it must be ~0.5."""
    rng = np.random.default_rng(1)
    n = 2500
    db = rng.normal(0, 10, n)
    bc = 3000 + np.cumsum(db)
    flat = np.r_[False, np.abs(db[:-1]) > 12]                 # flat the day after a big move
    r = np.where(flat, 0.0, rng.normal(0.0003, 0.01, n))
    out = am.analytics_ml(_days(n), 1e5 * np.cumprod(1 + np.r_[0, r[1:]]), bc)
    assert out["flat_share"] > 0.15
    assert all(c["auc_p_holm"] > 0.05 for c in out["classifiers"])
    assert 0.0 <= out["analog"]["up"] <= 1.0 and len(out["pca"]["points"]) > 100


def test_mc_ml_early_warning_and_archetypes():
    rng = np.random.default_rng(2)
    vals = rng.normal(50, 1000, 400)
    paths = 1e5 + np.c_[np.zeros(1000), np.cumsum(rng.choice(vals, size=(1000, 400)), axis=1)]
    out = am.mc_ml(paths, 1e5, real_path=1e5 + np.r_[0, np.cumsum(vals)])
    assert out["checkpoint_trades"] == 100 and 0.0 < out["bad_threshold_dd"]
    assert 0 <= out["already_bad_share"] < 0.2 and "maxdd_so_far <= " + str(round(out["bad_threshold_dd"], 2)) not in out["warning_rule"]
    best = max(out["classifiers"], key=lambda c: c["auc"])          # not-yet-bad paths only
    assert best["auc"] > 0.6 and best["auc_p_holm"] < 0.05
    assert len(out["archetypes"]) == 4 and abs(sum(a["share"] for a in out["archetypes"]) - 1) < 1e-9
    fin = [a["median_final_pct"] for a in out["archetypes"]]
    assert fin == sorted(fin, reverse=True)
    assert out["pca"]["explained"][0] > 0.5 and all(0 <= p <= 1 for p in out["pca"]["real_percentile"])
    assert "dd_now" in out["warning_rule"] or "maxdd_so_far" in out["warning_rule"] or "ret_so_far" in out["warning_rule"]


def test_verdict_reads_ml_findings():
    from backend.app.core.verdict import findings
    base = {"trades": 200, "net_profit": 1000.0}
    ids = {f["id"]: f["polarity"] for f in findings({**base, "ml_timing_gamma": -20.0, "ml_timing_t": -4.0, "ml_regime_flips": 2})}
    assert ids.get("ml_timing") == "weak" and ids.get("ml_regimes") == "info"
    assert {f["id"]: f["polarity"] for f in findings({**base, "ml_timing_gamma": 5.0, "ml_timing_t": 3.0})}.get("ml_timing") == "strength"
    mc = {"method": "trade_bootstrap", "ml": {"already_bad_share": 0.14, "bad_threshold_dd": 57.8, "checkpoint_trades": 100,
                                              "classifiers": [{"name": "Decision tree", "auc": 0.77, "auc_p_holm": 0.001}]}}
    ids = {f["id"] for f in findings(base, mc)}
    assert {"mc_early_dd", "mc_warning"} <= ids


def test_portfolio_ml_bets_risk_share_and_groups():
    from backend.app.core.portfolio import portfolio_ml
    rng = np.random.default_rng(3)
    f1, f2 = rng.normal(0, 1, 800), rng.normal(0, 1, 800)
    X = np.array([f1 + 0.1 * rng.normal(size=800), f1 + 0.1 * rng.normal(size=800), f2 + 0.1 * rng.normal(size=800),
                  2 * f2 + 0.1 * rng.normal(size=800)])                       # two independent pairs
    out = portfolio_ml(X, ["A", "B", "C", "D"])
    assert 1.8 < out["enb"] < 2.3                                                # ~2 independent bets, not 4
    assert sum(out["risk_share"]) == pytest.approx(1.0)
    assert out["risk_share"][3] > out["risk_share"][2] > out["risk_share"][0] * 0.9   # the 2x asset carries most risk
    near = {r["asset"]: r["partner"] for r in out["nearest"]}
    assert near["A"] == "B" and near["C"] == "D"
    assert any(sorted(g) == ["A", "B"] for g in out["groups"])
