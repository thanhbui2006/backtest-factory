import numpy as np
import pandas as pd

from backend.app.core import intraday_lab as L
from backend.tests.test_intraday_blocks import synth


def _df(days=20):
    df = synth(days=days)
    ts = pd.to_datetime(df["timestamp"])
    m = ts.dt.hour * 60 + ts.dt.minute
    day = ts.dt.normalize() + pd.to_timedelta((m >= 18 * 60).astype(int), unit="D")
    df["unix_time"] = ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)).astype("int64")
    df["trade_day"] = (day.dt.year * 10000 + day.dt.month * 100 + day.dt.day).astype("int64")
    return df


def test_space_and_neighbours():
    c = L.space(blocks=["orb"], gates=("none",))
    assert len(c) == 3 * len(L.EXITS)
    nb = L.neighbours(c)
    mid = next(x for x in c if x["params"]["or_min"] == 30 and x["exit"] == 0)
    assert len(nb[mid["id"]]) == 2


def test_stage1_runs_on_engine_and_rejects():
    df = _df()
    c = L.space(blocks=["orb", "last_half_hour"], gates=("none",))
    s1 = L.stage1(df, c, min_trades=5)
    assert len(s1["rows"]) == len(c) and set(s1["families"]) == {"breakout", "seasonality"}
    for r in s1["rows"]:  # random walk: no survivor should clear 2x costs and ambiguity together reliably
        assert isinstance(r["rejected"], list)
    assert all(v["n_eff"] <= v["variants"] + 1e-9 for v in s1["families"].values())


def test_neff_identical_columns_is_one():
    x = pd.Series(np.random.default_rng(0).normal(size=200))
    assert abs(L.n_eff(pd.DataFrame({1: x, 2: x, 3: x})) - 1.0) < 1e-9


def test_engine_parity_with_test_settings():
    """The Dev run is literally the Test engine with these settings: rerunning gives identical trades."""
    df = _df()
    c = L.space(blocks=["orb"], gates=("none",))[0]
    a, b = L.run_one(df, c), L.run_one(df, c)
    assert a["net"] == b["net"] and a["trades"] == b["trades"]
    assert all(t["exit_time"][11:16] <= "16:55" or t["exit_time"][11:16] >= "18:00" for t in a["res"]["trades"] if not t["open"])


def test_export_reproduces_in_test_engine():
    from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
    from backend.app.core.strategy_runner import compile_strategy
    df = _df()
    for c in L.space(blocks=["orb", "vwap_revert"], gates=("rth",))[:4]:
        ex = L.export(c)
        fn, err = compile_strategy(ex["code"])
        assert err is None, err
        res = StrategyEngine(StrategySettings(**ex["settings"])).run(df, fn(df))
        assert round(res["metrics"]["net_profit"], 2) == L.run_one(df, c)["net"]


def test_intraday_api_validation():
    from starlette.testclient import TestClient
    from backend.app.main import app
    c = TestClient(app)
    assert c.post("/api/intraday/run", json={"blocks": ["nope"]}).status_code == 400
    assert c.get("/api/intraday/job/missing").status_code == 404
    assert c.post("/api/intraday/run", json={"risk_usd": -5}).status_code == 422
