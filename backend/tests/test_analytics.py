import numpy as np
import pandas as pd
import pytest

from backend.app.core.analytics import (drawdown_events, omega_curve, tear_sheet, time_underwater, horizon_profile)


def _series(n=600, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-02", periods=n)
    r = rng.normal(0.0004, 0.01, n)
    eq = 100_000 * np.cumprod(1 + r)
    close = 3000 * np.cumprod(1 + rng.normal(0.0003, 0.012, n))
    return [int(d.strftime("%Y%m%d")) for d in days], eq, close, r


def test_drawdown_events_and_underwater_hand_case():
    w = np.array([1, 1.1, 1.0, 0.9, 1.1, 1.2, 1.15, 1.15])
    dd = w / np.maximum.accumulate(w) - 1
    dates = [f"d{i}" for i in range(len(w))]
    ev = drawdown_events(dd, dates)["events"]
    assert ev[0]["start"] == "d2" and ev[0]["trough"] == "d3" and ev[0]["end"] == "d4" and ev[0]["days"] == 2
    assert ev[0]["depth"] == pytest.approx(0.9 / 1.1 - 1, abs=1e-6)
    assert ev[1]["open"] and ev[1]["days"] == 2
    t = time_underwater(w)
    assert t["days"] == [0, 0, 1, 2, 0, 0, 1, 2] and t["longest"] == 2 and t["current"] == 2


def test_omega_at_zero_is_gain_over_loss_and_profile_exact():
    r = np.array([0.02, -0.01, 0.03, -0.02, 0.0])
    assert omega_curve(r)["omega_at_0"] == pytest.approx(0.05 / 0.03, rel=1e-5)
    w = np.cumprod(np.r_[1.0, 1 + r])
    p = horizon_profile(w, horizons=(2,))[0]
    x = w[2:] / w[:-2] - 1
    assert p["mean"] == pytest.approx(x.mean(), abs=1e-6) and p["p50"] == pytest.approx(np.median(x), abs=1e-6)


def test_tear_sheet_matches_independent_formulas():
    days, eq, close, r = _series()
    ts = tear_sheet(days, eq, close, [], 100_000)
    w = ts["rolling"]["window"]
    rs = pd.Series(r)
    np.testing.assert_allclose(ts["rolling"]["sharpe"][-1], rs[-w:].mean() / rs[-w:].std() * np.sqrt(ts["periods_per_year"]), rtol=1e-4)
    assert ts["periods_per_year"] == pytest.approx(260.9, abs=0.3)  # business days, no holiday calendar
    b = pd.Series(close).pct_change().fillna(0)
    beta = np.cov(rs[-w:], b[-w:])[0, 1] / b[-w:].var()
    assert ts["rolling"]["beta"][-1] == pytest.approx(beta, rel=1e-4)
    tail = rs[-w:].to_numpy()
    q = np.quantile(tail, 0.05)
    assert ts["rolling"]["cvar95"][-1] == pytest.approx(tail[tail <= q].mean(), rel=1e-4)
    y0 = ts["annual"]["years"][0]
    mask = pd.DatetimeIndex(pd.to_datetime([str(d) for d in days])).year == y0
    assert ts["annual"]["strategy"][0] == pytest.approx(np.prod(1 + r[mask]) - 1, rel=1e-5)
    assert ts["monthly_heatmap"]["years"][0] == y0
    assert ts["quantiles"]["Daily"]["n"] == len(r)
    assert ts["distribution"]["mean"] == pytest.approx(r.mean(), rel=1e-5)
    assert ts["crises"] and ts["crises"][0]["name"] == "COVID Crash"
    assert set(ts["regimes"]) <= {"Bull", "Sideways", "Bear", None} and len(ts["regimes"]) == len(days)
    assert ts["regimes"][:119] == [None] * 119 and ts["regimes"][200] is not None  # SMA needs 120 days of history


def test_monthly_trade_count_includes_empty_months_and_cost_share():
    days, eq, close, _ = _series(120)
    tr = [{"pnl": 9.0, "commission": 1.0, "entry_unix": 0, "exit_unix": 60, "qty": 1, "entry_price": 1.0},
          {"pnl": -11.0, "commission": 1.0, "entry_unix": 86400 * 70, "exit_unix": 86400 * 70 + 60, "qty": 1, "entry_price": 1.0}]
    t = tear_sheet(days, eq, close, tr, 100_000)["trades"]
    assert t["monthly_count"]["count"] == [1, 0, 1] and t["monthly_count"]["mean"] == pytest.approx(2 / 3)
    assert t["cost_share"] == pytest.approx(2 / (10 + 10))  # fees / |gross|: gross = 10 and -10


def test_trade_analytics_and_bad_equity():
    days, eq, close, _ = _series(30)
    trades = [{"pnl": 10.0, "commission": 1.0, "entry_unix": 0, "exit_unix": 7200, "qty": 2, "entry_price": 5.0},
              {"pnl": -4.0, "commission": 1.0, "entry_unix": 86400 * 40, "exit_unix": 86400 * 40 + 3600, "qty": 1, "entry_price": 6.0}]
    t = tear_sheet(days, eq, close, trades, 100_000, point_value=50)["trades"]
    assert t["cum_pnl"]["pnl"] == [10.0, 6.0] and t["total_cost"] == 2.0
    assert t["holding_hours"]["values"] == [2.0, 1.0] and t["notional"]["values"] == [500.0, 300.0]
    assert t["monthly_count"]["count"] == [1, 1]
    assert "error" in tear_sheet(days[:2], eq[:2], close[:2], [], 100_000)
    assert "error" in tear_sheet(days, np.r_[eq[:-1], -1.0], close, [], 100_000)
