import numpy as np
import pandas as pd
import pytest

from backend.app.core import result_ml as rm


def _bars(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    c = 3000 + np.cumsum(rng.normal(0, 5, n))
    return pd.DataFrame({"dt": idx, "open": c, "high": c + 3, "low": c - 3, "close": c,
                         "unix_time": idx.astype("int64") // 10 ** 9})


def _trades(df, rule, n=300, seed=1):
    """Trades whose outcome follows `rule(features)` (+ noise), entries spread over the data."""
    rng = np.random.default_rng(seed)
    out = []
    for k, i in enumerate(np.linspace(150, len(df) - 2, n).astype(int)):
        side = "BUY" if rng.random() < 0.5 else "SHORT"
        out.append({"side": side, "entry_unix": int(df["unix_time"].iloc[i]), "pnl": 0.0, "open": False})
    F = rm.trade_features(df, out)
    pnl = rule(F) + rng.normal(0, 1, len(F))
    for t, p in zip([t for t in out if int(t["entry_unix"]) in set(F["entry_unix"])], pnl):
        t["pnl"] = float(p)
    return out


def test_features_use_only_bars_up_to_entry():
    df = _bars()
    tr = [{"side": "BUY", "entry_unix": int(df["unix_time"].iloc[1000]), "pnl": 1.0}]
    a = rm.trade_features(df, tr)
    d2 = df.copy(); d2.loc[1000:, ["high", "low", "close"]] += 500        # the entry bar itself is not known yet either
    pd.testing.assert_frame_equal(a, rm.trade_features(d2, tr))


def test_planted_context_is_found_and_noise_is_not():
    df = _bars()
    sig = rm.trades_ml(df, _trades(df, lambda F: 2.0 * np.sign(F["move20_atr"])))
    assert sig["importance"][0]["feature"] == "move20_atr"
    assert max(c["auc"] for c in sig["classifiers"]) > 0.75
    assert min(c["auc_p_holm"] for c in sig["classifiers"]) < 0.01
    lg = next(c for c in sig["classifiers"] if c["model"] == "logistic")
    assert 0 < lg["kept"] < sig["n_test"] and lg["kept_mean_pnl"] > sig["all_test_mean_pnl"] > lg["skipped_mean_pnl"]
    noise = rm.trades_ml(df, _trades(df, lambda F: 0.0 * F["side"], seed=3))
    assert all(c["auc_p_holm"] > 0.05 for c in noise["classifiers"])     # no false discovery on pure noise
    with pytest.raises(ValueError):
        rm.trades_ml(df, _trades(df, lambda F: F["side"], n=40))


def test_ols_hc1_matches_textbook():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(500, 2)); y = 1 + 2 * X[:, 0] - X[:, 1] + rng.normal(0, 1, 500) * (1 + np.abs(X[:, 0]))
    r = rm.ols_hc1(y, X)
    np.testing.assert_allclose(r["b"], np.linalg.lstsq(np.c_[np.ones(500), X], y, rcond=None)[0])
    X1 = np.c_[np.ones(500), X]; e = y - X1 @ r["b"]; B = np.linalg.inv(X1.T @ X1)
    se = np.sqrt(np.diag(B @ (X1.T * e ** 2) @ X1 @ B) * 500 / 497)
    np.testing.assert_allclose(r["t"], r["b"] / se)


def test_grid_structure_finds_two_families_and_curvature():
    rng = np.random.default_rng(5)
    params = [{"a": a, "b": b} for a in range(1, 7) for b in range(1, 7)]
    f1, f2 = rng.normal(size=600), rng.normal(size=600)
    daily = [(f1 if p["a"] <= 3 else f2) + 0.2 * rng.normal(size=600) for p in params]   # two independent families
    fit = [-(p["a"] - 3.5) ** 2 - 0.1 * p["b"] for p in params]                           # interior optimum in a
    s = rm.grid_structure(daily, params, fit, ["a", "b"])
    assert s["pca"]["k90"] <= 3 and s["pca"]["explained"][0] + s["pca"]["explained"][1] > 0.85
    big = sorted(s["families"], key=lambda f: -f["n"])
    assert {p["a"] <= 3 for p in [f["representative"] for f in big[:2]]} == {True, False}
    terms = {t["term"]: t for t in s["regression"]["terms"]}
    assert terms["a²"]["b"] < 0 and terms["a²"]["t"] < -5 and terms["b"]["b"] < 0
    assert s["knn"]["best_smoothed"]["params"]["a"] in (3, 4)
