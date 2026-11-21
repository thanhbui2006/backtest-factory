"""Monte Carlo / prop firm maths against closed-form answers, regime breakdown, combining saved runs."""
import math

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from backend.app.core.metrics import breakdown, day_regimes
from backend.app.core.monte_carlo import synthetic_closes
from backend.app.core.prop_firm import PLANS, PropRules, prop_firm_monte_carlo, prop_scan
from backend.app.core.templates import DEFAULT_STRATEGY_CODE

UP, DOWN = [(100.0, 0.0, 100.0)], [(-100.0, -100.0, 0.0)]


def _pass(days, kind, size=1.0, seed=1, n=20_000):
    rules = PropRules(10_000, 300, 200, None, 5_000, drawdown_type=kind)
    return prop_firm_monte_carlo(days, rules, contracts=(size,), n_sims=n, seed=seed)["by_contracts"][0]


def test_static_drawdown_matches_gamblers_ruin():
    # fair +-100 walk, +300 before -200: b / (a + b) = 2 / 5
    assert abs(_pass([UP, DOWN], "static")["pass_pct"] - 40.0) < 1.2
    # a long pool of independent days (55% up): the closed form (1 - q^2) / (1 - q^5) with q = down / up share.
    # (A short hand-ordered pool has sample autocorrelation; the block bootstrap then rightly keeps its patterns.)
    from backend.app.core.timeseries import optimal_block
    flags = np.random.default_rng(11).random(600) < 0.55
    pool = [UP if f else DOWN for f in flags]
    assert optimal_block(np.where(flags, 1.0, -1.0)) == 1.0
    up = flags.mean()
    q = (1 - up) / up
    assert abs(_pass(pool, "static", seed=2)["pass_pct"] - 100 * (1 - q ** 2) / (1 - q ** 5)) < 1.2
    # twice the size: steps of 200, so two ups before one down = 1 / 3
    assert abs(_pass([UP, DOWN], "static", size=2.0, seed=3)["pass_pct"] - 100 / 3) < 1.2


def test_trailing_drawdown_matches_the_closed_form():
    # each new high must be followed by one more up before two downs: (2 / 3)^3
    for kind in ("intraday", "eod"):  # one step per day: both trail the same balances
        assert abs(_pass([UP, DOWN], kind)["pass_pct"] - 100 * (2 / 3) ** 3) < 1.2


def test_pass_rate_reports_its_sampling_error():
    r = _pass([UP, DOWN], "static", n=400)
    p = r["pass_pct"] / 100
    assert r["pass_se_pct"] == pytest.approx(100 * math.sqrt(p * (1 - p) / 400), abs=0.01)


def test_subscription_cost_counts_months_per_attempt_not_months_of_the_average():
    rng = np.random.default_rng(3)
    days = [[(float(p), min(float(p), 0.0), max(float(p), 0.0))] for p in rng.normal(40, 500, 120)]
    row = prop_scan(days, ["topstep_50k"], [1], n_sims=400, seed=7)["rows"][0]
    assert row["mean_attempt_months"] >= math.ceil(row["mean_attempt_days"] / 21) - 1
    assert row["cost_per_pass"] == pytest.approx(PLANS["topstep_50k"]["fee"] * row["mean_attempt_months"] / (row["pass_pct"] / 100), abs=0.01)
    # attempts end on day 1..60, so some pay 1 month and some 3: the mean is not a whole number
    assert row["mean_attempt_months"] != int(row["mean_attempt_months"])


def test_streaky_days_are_flagged_because_the_bootstrap_draws_days_independently():
    streaky = [UP] * 30 + [DOWN] * 30 + [UP] * 30 + [DOWN] * 30
    out = prop_firm_monte_carlo(streaky, PropRules(), n_sims=50)
    assert out["day_autocorr"] > 0.9 and out["day_autocorr_significant"]
    mixed = prop_firm_monte_carlo([UP, DOWN] * 60, PropRules(), n_sims=50)
    assert mixed["day_autocorr"] < 0  # alternating, still reported


def test_random_walk_has_the_real_volatility():
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.standard_t(4, 20_000) * 0.001))
    steps = np.concatenate([np.diff(synthetic_closes("random_walk", closes, rng)) for _ in range(20)])
    assert steps.std() == pytest.approx(np.diff(closes).std(), rel=0.01)


def _bars(days=160):
    """One bar per day: the range widens from 1 to 5; closes rise then fall."""
    d = pd.bdate_range("2024-01-01", periods=days)
    close = np.r_[np.linspace(100, 140, days // 2), np.linspace(140, 100, days - days // 2)]
    rng = np.linspace(1.0, 5.0, days)
    return pd.DataFrame({"timestamp": d.strftime("%Y-%m-%d 10:00:00"), "high": close + rng / 2, "low": close - rng / 2,
                         "close": close, "trade_day": (d.year * 10000 + d.month * 100 + d.day).to_numpy()})


def _trade(entry, pnl):
    return {"entry_time": entry, "exit_time": entry, "pnl": float(pnl), "pnl_pct": 0.0, "duration_bars": 1,
            "commission": 0.0, "mae_pct": 0.0, "mfe_pct": 0.0, "qty": 1.0, "side": "BUY", "open": False}


def test_regimes_use_only_days_before_the_trade():
    df = _bars()
    reg = day_regimes(df)
    wide = df.copy()
    wide.loc[100, "high"] += 500  # one huge day: it can only change the class of later days
    assert day_regimes(wide)[int(df["trade_day"].iloc[100])]["volatility"] == reg[int(df["trade_day"].iloc[100])]["volatility"]
    changed = df.copy()
    changed.loc[120:, ["high", "low", "close"]] *= 3  # the future changes
    again = day_regimes(changed)
    assert all(again[int(d)]["trend"] == reg[int(d)]["trend"] for d in df["trade_day"].iloc[:120])
    assert reg[int(df["trade_day"].iloc[10])] == {"volatility": "unknown", "trend": "unknown", "event_day": "No release"}


def test_breakdown_groups_trades_by_volatility_trend_and_event_day():
    df = _bars()
    ts, day = df["timestamp"].tolist(), df["trade_day"].tolist()
    trades = [_trade(ts[70], 100), _trade(ts[75], 50), _trade(ts[150], -70)]
    b = breakdown(trades, 10_000, df=df, events=frozenset([day[75]]))
    assert {g["group"]: g["net_profit"] for g in b["trend"]} == {"Above 50-day average": 150.0, "Below 50-day average": -70.0}
    assert {g["group"]: g["net_profit"] for g in b["event_day"]} == {"Release day": 50.0, "No release": 30.0}
    vol = {g["group"]: g["net_profit"] for g in b["volatility"]}
    assert vol["High range"] == -70.0 and sum(vol.values()) == 80.0


def test_saved_runs_combine_into_one_account():
    client = TestClient(__import__("backend.app.main", fromlist=["app"]).app)
    body = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE, "initial_capital": 10_000.0}
    a = client.post("/api/backtest/run", json=body).json()["run"]["run_id"]
    b = client.post("/api/backtest/run", json={**body, "direction": "short_only"}).json()["run"]["run_id"]
    res = client.post("/api/portfolio/runs", json={"run_ids": [a, b], "capital": 20_000})
    assert res.status_code == 200, res.text
    d = res.json()
    assert len(d["assets"]) == 2 and len(d["correlation"]) == 2
    assert d["metrics"]["net_profit"] == pytest.approx(sum(x["net_profit"] for x in d["assets"]), abs=0.05)
    assert client.post("/api/portfolio/runs", json={"run_ids": [a, "zzzz"], "capital": 1}).status_code == 404


def test_the_same_run_saved_from_two_requests_at_once_does_not_fail():
    from concurrent.futures import ThreadPoolExecutor
    from backend.app.core.runs import save_run
    prov = {"run_id": "abc123", "data": {}}
    eq, t = np.linspace(1, 2, 5000), np.arange(5000)
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(save_run, prov, "code", "", {}, {}, [], eq, t, []) for _ in range(80)]
    assert all(j.exception() is None for j in jobs)
