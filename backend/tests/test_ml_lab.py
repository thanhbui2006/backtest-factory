import numpy as np
import pandas as pd
import pytest

from backend.app.core import ml_lab as ml


def _df(n=2200, seed=0):
    idx = pd.bdate_range("2010-01-04", periods=n)
    rng = np.random.default_rng(seed)
    c = 3000 + np.cumsum(rng.normal(0, 10, n))
    o = c + rng.normal(0, 2, n)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 4, "low": np.minimum(o, c) - 4, "close": c,
                         "volume": 1000.0}, index=idx)


def test_features_are_causal():
    df = _df()
    a = ml.features(df)
    d2 = df.copy(); d2.iloc[1500:, :4] += 300
    b = ml.features(d2)
    pd.testing.assert_frame_equal(a.iloc[:1500], b.iloc[:1500])


def test_panel_labels_and_purge():
    df = _df()
    p = ml.weekly_panel({"X": df}, df.index[-1])
    assert (p["label_end"] > p.index).all()
    # label = next week-end close minus this one, over sigma
    i = 40
    c = df["close"]
    assert p["y"].iloc[i] == pytest.approx((c[p["label_end"].iloc[i]] - c[p.index[i]]) / p["sigma"].iloc[i])
    wf = ml.walk_forward(p)
    P = wf["panel"]
    for f in wf["folds"]:
        start = P.loc[P["dt"].dt.year == f["year"], "dt"].min()
        before = P["dt"] < start
        assert f["purged"] >= 1                                   # the last training week reaches into the test year
        assert f["train"] == int((before & (P["label_end"] < start)).sum())  # no training label reaches the test year
        assert f["train"] + f["purged"] == int(before.sum())


def test_fit_score_sees_only_training_rows_and_bounded():
    rng = np.random.default_rng(1)
    Xtr, Xte = rng.normal(size=(400, 10)), rng.normal(size=(100, 10))
    ytr = rng.normal(size=400)
    for m in ml.MODELS:
        s = ml.fit_score(m, Xtr, ytr, Xte)
        assert s.shape == (100,) and np.all(np.abs(s) <= 1)
        np.testing.assert_allclose(s, ml.fit_score(m, Xtr, ytr, Xte))            # deterministic with the seed
        Xte2 = Xte.copy(); Xte2[50:] += 9                                         # scoring other rows cannot move these
        np.testing.assert_allclose(s[:50], ml.fit_score(m, Xtr, ytr, Xte2)[:50])


def test_nonlinear_signal_is_found_by_trees_not_by_linear():
    """y = |x0| - 0.8 (a U-shape, zero linear correlation): forest and k-NN pick it up, OLS cannot."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, 10)); y = np.abs(X[:, 0]) - 0.8 + rng.normal(0, 0.5, 3000)
    tr, te = slice(0, 2000), slice(2000, None)
    ic = {m: np.corrcoef(ml.fit_score(m, X[tr], y[tr], X[te]), y[te])[0, 1] for m in ("linear", "forest", "knn", "tree")}
    assert ic["forest"] > 0.3 and ic["knn"] > 0.2 and ic["tree"] > 0.3 and abs(ic["linear"]) < 0.08
