"""Sharpe confidence interval, MinTRL, haircut, edge trend, Monte Carlo model fit, haircut simulations."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from starlette.testclient import TestClient

from backend.app.core import trials
from backend.app.core.confidence import confidence_report, edge_factor, edge_trend, haircut_sharpe, min_track_record
from backend.app.core.monte_carlo import model_fit, run_monte_carlo
from backend.app.core.prop_firm import haircut_days
from backend.app.core.strategy_engine import StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.core.templates import SMA_CROSS
from backend.app.data.loader import load_dataset
from backend.app.main import app


def test_min_track_record_is_the_paper_formula_and_grows_with_fat_tails():
    sr, skew, kurt = 0.05, -0.5, 8.0
    want = 1 + (1 - skew * sr + (kurt - 1) / 4 * sr ** 2) * (norm.ppf(0.95) / sr) ** 2
    assert min_track_record(sr, skew, kurt) == pytest.approx(want)
    assert min_track_record(sr, 0.0, 3.0) < want
    assert min_track_record(-0.1, 0.0, 3.0) is None


def test_haircut_matches_harvey_liu_bonferroni_example():
    # t = 3.66 with 200 tests is exactly the 5% Bonferroni hurdle, so the adjusted t is 1.96
    years = 10.0
    sr = 3.66 / math.sqrt(years)
    h = haircut_sharpe(sr, years, 200)
    assert h * math.sqrt(years) == pytest.approx(1.96, abs=0.01)
    assert haircut_sharpe(sr, years, 1) == pytest.approx(sr)
    assert haircut_sharpe(1.0, 1.0, 10 ** 6) == 0.0            # nothing left
    assert haircut_sharpe(50.0, 10.0, 100) > 40               # extreme t does not overflow


def _days(r):
    days = pd.bdate_range("2015-01-01", periods=len(r))
    return (days.year * 10000 + days.month * 100 + days.day).to_numpy()


def test_confidence_interval_covers_the_true_sharpe_about_95_percent():
    hits = 0
    for seed in range(60):
        true = 1.0                                     # annual Sharpe of the generating process
        r = np.random.default_rng(seed).normal(0.05 / math.sqrt(252), 0.05, 756)
        c = confidence_report(r, _days(r), reps=300, seed=seed)
        hits += c["sharpe_ci95"][0] <= true <= c["sharpe_ci95"][1]
    assert 0.85 <= hits / 60 <= 1.0


def test_report_fields_and_enough_data_flag():
    r = np.random.default_rng(1).normal(0.001, 0.01, 2520)
    c = confidence_report(r, _days(r), n_trials=12, total_trials=500, reps=200)
    d = pd.to_datetime(_days(r).astype(str))
    calendar_years = (d[-1] - d[0]).days / 365.25 * len(r) / (len(r) - 1)  # n observations span n-1 gaps
    assert c["years"] == pytest.approx(calendar_years, abs=0.005) and c["haircut_sharpe"] < c["sharpe"]
    assert c["enough_data"] == (c["min_track_record_years"] <= c["years"])
    assert c["n_trials"] == 12 and c["total_trials"] == 500


def test_crypto_days_are_not_counted_as_252_per_year():
    from backend.app.core.confidence import days_per_year
    d = pd.date_range("2021-01-01", periods=731)  # two calendar years, every day trades
    days = (d.year * 10000 + d.month * 100 + d.day).to_numpy()
    assert days_per_year(days) == pytest.approx(365.25, abs=0.3)
    r = np.random.default_rng(2).normal(0.001, 0.01, 731)
    assert confidence_report(r, days, reps=50)["years"] == pytest.approx(2.0, abs=0.01)


def test_trend_detects_a_real_decline_and_is_honest_about_power():
    rng = np.random.default_rng(0)
    n = 2520
    falling = rng.normal(0, 0.01, n) + np.linspace(0.004, -0.004, n)
    flat = rng.normal(0.001, 0.01, n)
    a, b = edge_trend(falling, _days(falling)), edge_trend(flat, _days(flat))
    assert a["declining"] and a["slope_per_year"] < 0
    assert not b["declining"] and b["detectable_slope_per_year"] > 0
    assert [y["year"] for y in b["years"]][:2] == [2015, 2016]


def test_trend_refuses_too_little_data():
    r = np.zeros(30) + 0.001
    assert edge_trend(r, _days(r)) is None


def test_edge_factor_scales_and_never_exceeds_one():
    assert edge_factor({"sharpe": 1.0, "haircut_sharpe": 0.8}) == pytest.approx(0.8)
    assert edge_factor({"sharpe": -1.0, "haircut_sharpe": None}) == 1.0
    assert edge_factor({"sharpe": 1.0, "haircut_sharpe": 0.0}) == 0.0


def test_registry_keeps_effective_trials():
    d = ("x.csv", "1h", None, None)
    assert trials.peek("code", d) == {"total": 0, "effective": 0.0}
    trials.record("code", d, "grid", 1000, 20.5)
    trials.record("code", d, "wfo", 10)
    assert trials.peek("code", d) == {"total": 1010, "effective": 30.5}


def test_haircut_days_removes_the_edge_and_only_on_days_that_traded():
    days = [[(100.0, -10.0, 120.0), (50.0, -5.0, 60.0)], [(0.0, 0.0, 0.0)], [(-50.0, -60.0, 0.0)]]
    out = haircut_days(days, 0.5)              # total 100, remove 50, over 2 active days = 25 a day
    assert sum(s[0] for d in out for s in d) == pytest.approx(50.0)
    assert out[1] == days[1]
    assert out[2][0][0] == pytest.approx(-75.0) and out[2][0][1] == pytest.approx(-85.0)
    assert out[0][0][0] == pytest.approx(87.5) and out[0][0][2] == pytest.approx(107.5)
    assert haircut_days(days, 1.0) == days


def _mc(method, **kw):
    fn, _ = compile_strategy(SMA_CROSS)
    df = load_dataset("BTC_USDT_1h.csv")
    return run_monte_carlo(df, fn, StrategySettings(direction="long_short"), method=method, n_sims=20, **kw)


def test_haircut_lowers_only_the_edge_in_trade_resampling():
    base, cut = _mc("trade_shuffle"), _mc("trade_shuffle", edge_k=0.5)
    assert cut["total_return_pct"]["p50"] < base["total_return_pct"]["p50"]
    assert _mc("trade_shuffle", edge_k=1.0)["total_return_pct"] == base["total_return_pct"]


def test_fit_does_not_disturb_the_simulation_results():
    from backend.app.core import monte_carlo as mc
    a = _mc("block_bootstrap", seed=7)
    saved, mc.model_fit = mc.model_fit, lambda *x, **k: None
    try:
        assert _mc("block_bootstrap", seed=7)["total_return_pct"] == a["total_return_pct"]
    finally:
        mc.model_fit = saved
    assert a["model_fit"]["paths"] > 0 and len(a["model_fit"]["pp"]["real"]) == len(a["model_fit"]["pp"]["model"])
    assert _mc("trade_shuffle").get("model_fit") is None


def test_fit_rejects_a_thin_tailed_model_of_fat_tailed_returns():
    rng = np.random.default_rng(0)
    r = rng.standard_t(2.5, 20000) * 0.001
    # clustered volatility
    r *= np.repeat(rng.choice([0.5, 3.0], 400), 50)
    closes = 100 * np.cumprod(1 + np.clip(r, -0.3, 0.3))
    gbm, boot = model_fit("gbm", closes, seed=1), model_fit("block_bootstrap", closes, seed=1, block_size=50)
    assert not gbm["fits"] and gbm["failed"]
    assert boot["ks"] < gbm["ks"] and boot["tail_ratio"] == pytest.approx(1.0, abs=0.4)
    assert abs(boot["acf_abs_model"] - boot["acf_abs_real"]) < abs(gbm["acf_abs_model"] - gbm["acf_abs_real"])


def test_api_reports_confidence_and_haircut_flag():
    c = TestClient(app)
    body = {"filename": "BTC_USDT_1h.csv", "strategy_code": SMA_CROSS, "direction": "long_short"}
    d = c.post("/api/backtest/run", json=body).json()
    assert d["confidence"]["n_trials"] == 1 and "sharpe_ci95" in d["confidence"]
    m = c.post("/api/backtest/montecarlo", json={**body, "n_sims": 20, "haircut": True}).json()
    assert m["haircut"]["factor"] == 1.0               # no search yet: nothing to take off
    trials.record(SMA_CROSS, ("BTC_USDT_1h.csv", "raw", None, None), "grid", 1000, 500.0)
    m2 = c.post("/api/backtest/montecarlo", json={**body, "n_sims": 20, "haircut": True}).json()
    assert m2["haircut"]["factor"] < 1.0 and m2["haircut"]["n_trials"] == 500.0
