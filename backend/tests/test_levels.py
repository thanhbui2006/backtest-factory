import numpy as np
import pandas as pd
import pytest

from backend.app.core import levels as lv


def _fake(n_days=20, per=200, seed=0):
    rng = np.random.default_rng(seed); rows = []
    t = 1_750_000_000
    mid = 5000.0
    for d in range(n_days):
        for m in range(per):
            ofi = rng.normal(0, 100); deep = rng.normal(0, 30)
            dp_ticks = 0.01 * ofi + 0.01 * deep + rng.normal(0, 0.5)
            m0 = mid; mid = mid + dp_ticks * 0.25
            buy = max(0, 50 + 0.3 * ofi + rng.normal(0, 20)); sell = max(0, 50 - 0.3 * ofi + rng.normal(0, 20))
            hi, lo = max(m0, mid) + 0.25, min(m0, mid) - 0.25
            rows.append([t + (d * 86400) + m * 60, m0, mid, ofi, deep, 0, 0, 0, 10, 50, buy, sell, m0, hi, lo, mid, buy + sell, 5])
    cols = ["t", "mid0", "mid1", "ofi1", "ofi2", "ofi3", "ofi4", "ofi5", "depth1", "depth5", "buy_vol", "sell_vol",
            "open", "high", "low", "close", "volume", "n_q"]
    return pd.DataFrame(rows, columns=cols)


def test_features_and_ladder_ordering():
    d = lv.features(_fake(), 0.25)
    assert (d["mlofi"] == d[[f"ofi{m}" for m in range(1, 6)]].sum(axis=1)).all()
    r = lv.h5(d, reps=50)
    # planted: price depends on level 1 and level 2, so MLOFI beats OFI1, both beat the bar proxies
    assert r["r2"]["L2 · MLOFI 1-5"] > r["r2"]["L1 · OFI best quotes"] > max(r["r2"]["Nến · BVC"], r["r2"]["Nến · CLV"]) * 0.5
    assert 0 < r["ratio_l1_l2"] < 1


def test_bvc_uses_previous_day_sigma_only():
    d0 = _fake(n_days=5)
    a = lv.features(d0, 0.25)
    d1 = d0.copy(); last = d1["t"] >= d1["t"].iloc[-200]
    d1.loc[last, "close"] += 100                                   # change the last day
    b = lv.features(d1, 0.25)
    first4 = a["t"] < d0["t"].iloc[-200]
    np.testing.assert_allclose(a.loc[first4, "bvc"], b.loc[b["t"] < d0["t"].iloc[-200], "bvc"])


def test_h6_finds_no_edge_in_unpredictable_data():
    r = lv.h6(lv.features(_fake(), 0.25))
    for v in r["by_feature"].values():
        assert not v["pass"]
