import numpy as np
import pandas as pd
import pytest

from backend.app.core import discovery as dc
from backend.app.core import workshop as ws


def _df(n=2600, seed=0, drift=0.0):
    idx = pd.bdate_range("2010-01-04", periods=n)
    rng = np.random.default_rng(seed)
    c = 3000 + np.cumsum(drift + rng.normal(0, 10, n))
    return pd.DataFrame({"open": c, "high": c + 5, "low": c - 5, "close": c, "volume": 1000.0}, index=idx)


def test_filters_are_causal_and_gate_only():
    df = _df()
    base = ws.run_source(ws.build_source([{"block": "tsmom", "params": {"lookback": 63}}]), df)
    for f in ws.FILTERS:
        src = ws.build_source([{"block": "tsmom", "params": {"lookback": 63}}], "mean", f)
        a = ws.run_source(src, df)
        d2 = df.copy(); d2.iloc[2000:, :4] += 500
        np.testing.assert_allclose(a[:2000], ws.run_source(src, d2)[:2000], err_msg=f)
        assert np.all((a == 0) | (a == base)), f                      # a filter only switches the signal off
    with pytest.raises(ValueError):
        ws.build_source([{"block": "tsmom"}], "mean", "os.system")


def test_space_size_seeds_and_neighbours():
    c = dc.space()
    singles = sum(len(v) for v in dc.GRIDS.values()) * 4 * 2
    assert sum(x["kind"] == "single" for x in c) == singles
    from itertools import combinations
    pairs = sum(dc.FAMILY[a] != dc.FAMILY[b] for a, b in combinations(dc.GRIDS, 2))
    assert sum(x["kind"] == "pair" for x in c) == pairs * 4 * 2          # same-family pairs skipped
    c2 = dc.space(seeds=[{"block": "tsmom", "params": {"lookback": 300}}])
    seeded = [x for x in c2 if x["seed"]]
    assert seeded and all(x["signals"][0]["params"]["lookback"] == 300 for x in seeded)
    nb = dc.neighbours(c2)
    one = next(x for x in seeded if x["filter"] == "none" and x["rebalance"] == "weekly")
    lbs = sorted(c2[j]["signals"][0]["params"].get("lookback") for j in nb[one["id"]] if c2[j]["rebalance"] == "weekly")
    assert lbs == [252, 504]                                               # grid neighbours on either side


def test_robust_sharpe_formula():
    assert dc.robust_sharpe(0.9, 1.0, [0.2, 0.4]) == pytest.approx(0.4)   # median(1, .2, .4) = .4
    assert dc.robust_sharpe(0.1, 1.0, [0.9, 1.1]) == pytest.approx(0.1)   # cost-limited
    assert dc.robust_sharpe(None, 1.0, []) is None


def test_criterion_beats_raw_sharpe_on_simulation():
    """Planted smooth edge (5-point plateau, cheap) vs zero-edge families vs a 'cost trap' (big gross, thin net).
    Pick the top by raw net Sharpe or by robust Sharpe in-sample; score = true net edge of the pick."""
    T, edge_rs, edge_raw = 2500, [], []
    for seed in range(300):
        rng = np.random.default_rng(seed)
        mu_net, cost, rets = [], [], []
        fams = [("plateau", 0.03, 0.0)] + [("noise", 0.0, 0.0)] * 8 + [("trap", 0.065, 0.06)]
        for name, g, cst in fams:
            common = rng.normal(0, 1, T)
            for i in range(5):
                x = 0.8 * common + 0.6 * rng.normal(0, 1, T) + g - cst
                rets.append((x, cst)); mu_net.append(g - cst); cost.append(cst)
        srs = [x.mean() / x.std() for x, _ in rets]
        sr2 = [(x - c).mean() / (x - c).std() for x, c in rets]
        rs = []
        for k in range(len(rets)):
            i = k % 5
            nbs = [srs[k - 1]] if i > 0 else []
            nbs += [srs[k + 1]] if i < 4 else []
            rs.append(dc.robust_sharpe(sr2[k], srs[k], nbs))
        a, b = int(np.argmax(rs)), int(np.argmax(srs))
        edge_rs.append(mu_net[a]); edge_raw.append(mu_net[b])
    rs, raw = np.array(edge_rs), np.array(edge_raw)
    # measured: planted pick 60.7% vs 53.7%; cost trap 0% vs 8.3%; mean true edge .0182 vs .0165
    assert np.mean(rs > 0.02) > np.mean(raw > 0.02)
    assert np.mean(np.isclose(rs, 0.005)) < 0.25 * np.mean(np.isclose(raw, 0.005))
    assert rs.mean() > raw.mean()


def test_run_ranks_and_short_list(tmp_path, monkeypatch):
    monkeypatch.setattr(dc, "LEDGER_DIR", str(tmp_path))
    frames = {"X": _df(drift=0.6, seed=1), "Y": _df(seed=2)}
    insts = {"X": {"point_value": 50.0, "tick": 0.25}, "Y": {"point_value": 50.0, "tick": 0.25}}
    cands = [c for c in dc.space(filters=("none", "vol_low")) if c["kind"] == "single"]
    res = dc.run(frames, insts, cands, "2016-12-31")
    assert res["n"] == len(cands) and res["eff"]["n_eff"] <= len(cands)
    assert 1 <= len(res["short"]) <= 6
    best = next(r for r in res["rows"] if r["id"] == res["short"][0])
    assert best["family"] == "trend"                                        # the drift is a trend
    for r in res["rows"]:
        assert r["verdict"]["grade"] in "ABC"
    led = dc.register(cands, ["X", "Y"], "1D", "2016-12-31")
    assert led["n"] == len(cands) and dc.register(cands, ["X", "Y"], "1D", "2016-12-31")["registered_at"] == led["registered_at"]
    led["short"] = res["short"]
    o = dc.oos_for_short(res, led, 1e6)
    assert set(o) == {str(i) for i in res["short"]} and led["oos_views"] == 1


def test_api_rejects_bad_filter_and_duplicate_symbols():
    from fastapi.testclient import TestClient
    from backend.app.main import app
    c = TestClient(app)
    assert c.post("/api/discovery/run", json={"filters": ["rm"]}).status_code == 400
    assert c.post("/api/discovery/run", json={"symbols": ["ES", "ES"]}).status_code == 400
    assert c.post("/api/paper/nope/local").status_code == 404


def test_always_long_is_flagged_as_beta(tmp_path, monkeypatch):
    frames = {"X": _df(drift=0.8, seed=4)}
    insts = {"X": {"point_value": 50.0, "tick": 0.25}}
    cands = [c for c in dc.space(filters=("none",), rebalances=("monthly",), pairs=False) if c["blocks"] == ["vol_managed"]]
    res = dc.run(frames, insts, cands, "2016-12-31")
    assert res["hold"]["sharpe"] > 0
    assert all(r["beta_corr"] > 0.7 and any("beta" in w for w in r["verdict"]["why"]) for r in res["rows"])


def test_selection_checks_cpcv_and_walk_forward_on_planted_edge():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2010-01-04", periods=2600)
    T, N = len(idx), 12
    X = rng.normal(0, 0.01, (T, N))
    X[:, 4:8] += 0.0012                                   # a 4-cell plateau with a real edge (~1.9 Sharpe)
    X[:, 0] += rng.normal(0, 0.01, T) * 0 + 0.0           # noise column untouched
    C = np.full((T, N), 0.0001)
    ids = list(range(N))
    nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < N] for i in ids}
    out = dc.selection_checks(X, C, nb, ids, idx, rng.normal(0, 0.01, T))
    assert out["cpcv"]["paths"] == 5 and out["cpcv"]["robust"]["median_sharpe"] > 1.0
    wf = out["walk_forward"]
    assert wf["years"][0] == 2013 and all(4 <= a <= 7 for a, _ in wf["picks"])   # always picks inside the plateau
    assert wf["robust"]["sharpe"] > 1.0
    # the rule sees only training rows: changing the last year cannot change the picks made before it
    X2 = X.copy(); X2[idx.year == 2019] *= -5
    out2 = dc.selection_checks(X2, C, nb, ids, idx, np.zeros(T))
    k = wf["years"].index(2019)
    assert out2["walk_forward"]["picks"][:k + 1] == wf["picks"][:k + 1]
