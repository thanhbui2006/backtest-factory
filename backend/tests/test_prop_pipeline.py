import numpy as np
import pandas as pd

from backend.app.core import prop_pipeline as P
from backend.tests.test_intraday_lab import _df


def test_edge_scan_finds_planted_hour_and_ignores_noise():
    df = _df(days=60)
    m = pd.to_datetime(df["timestamp"]).dt.hour
    plant = (m == 10).to_numpy()
    df.loc[plant, "close"] = df.loc[plant, "close"] + 3.0  # +3 points on every 10:xx bar
    out = P.edge_scan(df, cost_pts=0.5)
    hours = {r["bucket"]: r for r in out["by"]["hour"]}
    assert hours[10]["significant"] and hours[10]["beats_cost"]
    assert sum(r["significant"] for r in out["by"]["hour"]) <= 3  # BH keeps false hits rare
    assert out["verdict"] in ("edge", "no edge")


def test_oos_check_rules():
    is_m = {"net": 10_000, "trades": 400, "avg": 25.0, "pf": 1.4, "win": 0.55}
    good = {"net": 3_000, "trades": 120, "avg": 20.0, "pf": 1.3, "win": 0.52}
    bad = {"net": 3_000, "trades": 120, "avg": 8.0, "pf": 1.05, "win": 0.40}
    assert P.oos_check(is_m, good, cost=4.0)["pass"]
    r = P.oos_check(is_m, bad, cost=4.0)
    assert not r["pass"] and sum(not c["pass"] for c in r["criteria"]) >= 3


def test_portfolio_risk_sweep_monotone_survival():
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=300, freq="B")
    a = pd.Series(rng.normal(40, 300, 300), index=days)
    b = pd.Series(rng.normal(30, 250, 300), index=days)
    out = P.portfolio_risk({"A": a, "B": b}, base_risk=300.0, risks=(100, 300, 600), n_sims=300)
    assert abs(out["corr"][0][1]) < 0.3
    surv = [r["funded_60d_survival_pct"] for r in out["sweep"]]
    assert surv[0] >= surv[-1]  # more risk per trade never helps the funded account survive
    assert out["pick"] is None or out["pick"]["funded_60d_survival_pct"] >= 85
