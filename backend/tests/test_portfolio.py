import numpy as np
import pytest

from backend.app.core.portfolio import combine


def test_daily_pnl_sums_with_carry_forward():
    a = {"name": "A", "initial_capital": 1000, "days": [1, 2, 3, 4], "equity": [1000, 1100, 1050, 1200]}
    b = {"name": "B", "initial_capital": 1000, "days": [2, 4, 5], "equity": [900, 950, 1000]}  # no bar on day 3
    r = combine([a, b], capital=5000)
    assert r["days"] == [1, 2, 3, 4, 5]
    assert r["equity"] == [5000, 5000, 4950, 5150, 5200]  # (0+0),(100-100),(50-100),(200-50),(200+0)
    m = r["metrics"]
    assert m["net_profit"] == 200 and m["max_drawdown"] == 50 and m["max_drawdown_pct"] == pytest.approx(1.0)
    assert [x["net_profit"] for x in r["assets"]] == [200, 0]
    assert r["assets"][0]["share_of_profit_pct"] == 100.0


def test_offsetting_assets_diversify():
    rng = np.random.default_rng(1)
    x = np.concatenate(([0.0], np.cumsum(rng.normal(0, 10, 299))))  # equity starts at its initial capital
    days = list(range(1, 301))
    r = combine([{"name": "up", "initial_capital": 1000, "days": days, "equity": (x + 1000).tolist()},
                 {"name": "down", "initial_capital": 2000, "days": days, "equity": (2000 - x).tolist()}], capital=1e5)
    assert r["correlation"][0][1] == pytest.approx(-1.0)
    assert r["metrics"]["max_drawdown"] == pytest.approx(0.0, abs=1e-6)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        combine([{"name": "A", "initial_capital": 0, "days": [1], "equity": [1]}], capital=1)
    with pytest.raises(ValueError):
        combine([{"name": "A", "initial_capital": 0, "days": [2, 1], "equity": [1, 2]},
                 {"name": "B", "initial_capital": 0, "days": [1], "equity": [1]}], capital=1)


def test_reports_the_day_the_combined_account_is_wiped():
    a = {"name": "A", "initial_capital": 0, "days": [1, 2, 3], "equity": [0, -600, -200]}
    b = {"name": "B", "initial_capital": 0, "days": [1, 2, 3], "equity": [0, -500, 0]}
    assert combine([a, b], capital=1000)["ruined_day"] == 2
    assert combine([a, b], capital=5000)["ruined_day"] is None
