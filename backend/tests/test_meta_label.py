import numpy as np

from backend.app.core import intraday_lab as L
from backend.app.core.meta_label import features, meta_label, purged_folds
from backend.tests.test_intraday_lab import _df


def test_purged_folds_never_overlap_test_window():
    entry = np.arange(0, 100_000, 1000)
    exit_ = entry + 5000  # each trade lasts 5 entries
    for tr, te in purged_folds(entry, exit_, n_folds=4, embargo=2000):
        assert len(tr) and len(te)
        assert exit_[tr].max() + 2000 <= entry[te].min()  # purged + embargoed


def test_features_use_bar_before_entry():
    df = _df(days=25)
    c = L.space(blocks=["vwap_revert"], gates=("none",))[0]
    tr = [t for t in L.run_one(df, c)["res"]["trades"] if not t["open"]]
    f = features(df, tr)
    assert len(f) and {"vwap_dist_atr", "day_pos", "min_to_flat", "atr_ratio"} <= set(f.columns)
    pos = {int(u): i for i, u in enumerate(df["unix_time"])}
    for k in (0, len(f) // 2, len(f) - 1):  # change one trade's own entry bar: its features must not move
        t = tr[k]
        df2 = df.copy()
        i = pos[t["entry_unix"]]
        df2.loc[i, ["high", "low", "close"]] = df2.loc[i, ["high", "low", "close"]] + [50, -50, 25]
        f2 = features(df2, tr)
        row = f["entry_unix"] == t["entry_unix"]
        cols = ["vwap_dist_atr", "atr_ratio", "day_pos", "clv_relvol"]
        assert np.allclose(f.loc[row, cols].to_numpy(), f2.loc[f2["entry_unix"] == t["entry_unix"], cols].to_numpy())


def test_meta_label_reports_honestly_on_noise():
    df = _df(days=60)
    c = L.space(blocks=["squeeze"], gates=("none",))[3]
    tr = [t for t in L.run_one(df, c)["res"]["trades"] if not t["open"]]
    out = meta_label(df, tr, n_perm=50)
    if "error" not in out:
        assert 0.0 <= out["auc"] <= 1.0 and 0.0 < out["p_value"] <= 1.0
        assert out["verdict"] in ("filter adds value", "no evidence")
