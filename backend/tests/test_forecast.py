"""Live forecast: haircut edge + stationary bootstrap of daily P&L, Triple Penance closed forms, tripwires."""
import numpy as np
import pytest
from scipy.stats import norm

from backend.app.core import forecast as F


def test_triple_penance_closed_forms():
    mu, sd = 10.0, 100.0
    out = F.penance(mu, sd, 0.95)
    z = norm.ppf(0.95)
    assert out["max_dd"] == pytest.approx((z * sd) ** 2 / (4 * mu))
    assert out["max_tuw_days"] == pytest.approx((z * sd / mu) ** 2)
    assert out["max_tuw_days"] == pytest.approx(4 * out["days_to_max_dd"])  # the triple penance: 3x more to recover
    assert F.penance(-1.0, sd, 0.95) is None


def test_forecast_matches_iid_theory_and_haircut():
    rng = np.random.default_rng(0)
    pnl = rng.normal(20.0, 200.0, 1000)
    full = F.live_forecast(pnl, edge_factor=1.0, horizon=252, sims=4000, seed=1)
    half = F.live_forecast(pnl, edge_factor=0.5, horizon=252, sims=4000, seed=1)
    m = pnl.mean()
    assert full["pnl"]["p50"] == pytest.approx(252 * m, rel=0.15)
    # haircut keeps the scatter and halves the mean
    assert half["pnl"]["p50"] == pytest.approx(252 * m * 0.5, rel=0.25)
    assert half["prob_loss_pct"] > full["prob_loss_pct"]
    # the closed form is the 95% quantile of the loss from a fresh peak at its worst single horizon (max over t of a
    # quantile); the path max drawdown is the quantile of a max over t, so it is at least as large
    assert full["penance"]["max_dd"] <= full["max_dd"]["p95"]
    # and the closed form matches a direct simulation of its own definition
    mu, sd = pnl.mean(), pnl.std(ddof=1)
    t = np.arange(1, 2000)
    direct = np.max(norm.ppf(0.95) * sd * np.sqrt(t) - mu * t)
    assert full["penance"]["max_dd"] == pytest.approx(direct, rel=0.01)


def test_tripwires_are_monotone_bands():
    rng = np.random.default_rng(2)
    pnl = rng.normal(15.0, 150.0, 800)
    out = F.live_forecast(pnl, edge_factor=0.7, horizon=252, sims=3000, seed=0)
    rows = out["tripwires"]
    assert [r["day"] for r in rows] == sorted(r["day"] for r in rows)
    for r in rows:
        assert r["p1"] <= r["p5"] <= r["p50"]
    # a real result inside the 5% band is "normal"; a value under p1 is flagged
    assert F.check_live(out, day=63, cum_pnl=rows[1]["p50"])["status"] == "on track"
    assert F.check_live(out, day=63, cum_pnl=rows[1]["p1"] - 1)["status"] == "broken"


def test_short_history_returns_none():
    assert F.live_forecast(np.ones(10), 1.0) is None
