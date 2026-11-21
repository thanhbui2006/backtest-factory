"""Prop-firm evaluation simulator (course lesson 10 / Live 003, Apex 50K EOD rules by default)."""
import numpy as np
import pytest

from backend.app.core.prop_firm import PropRules, prop_firm_monte_carlo, simulate_account

RULES = PropRules(start_balance=50_000, profit_target=3_000, max_drawdown=2_000, daily_loss_limit=1_000, max_days=30)


def day(*trades):
    """A day is a list of (pnl, mae[, mfe]) steps, in order; mae <= 0 is the worst open loss, mfe >= 0 the best."""
    return [tuple(float(x) for x in t) for t in trades]


def test_passes_when_target_reached():
    out = simulate_account([day((1500, -100)), day((1600, -50))], RULES)
    assert out == {"result": "pass", "days": 2, "balance": 53_100.0}


def test_daily_loss_limit_stops_the_day_but_trailing_drawdown_fails_the_account():
    days = [day((-1200, -1200), (5000, 0)), day((-500, -500)), day((-600, -600))]
    out = simulate_account(days, RULES)
    # Day 1: the trade is liquidated at the 1,000 daily limit (49,000) and the +5,000 trade is never taken.
    # Day 3: 49,000 - 500 - 600 = 47,900 <= threshold 48,000 -> failed.
    assert out["result"] == "fail" and out["days"] == 3 and out["balance"] == 47_900.0


def test_intraday_excursion_breaches_trailing_threshold():
    # EOD peak 51,500 moves the threshold to 49,500; a trade that dips 2,100 intraday fails even if it closes green.
    no_dll = PropRules(**{**RULES.__dict__, "daily_loss_limit": None})
    out = simulate_account([day((1500, 0)), day((100, -2100))], no_dll)
    assert out["result"] == "fail" and out["days"] == 2


def test_threshold_trails_only_end_of_day_balances():
    # Intraday +1,800 then -1,700 nets +100: EOD peak is 50,100, so the threshold is 48,100, not 49,800.
    out = simulate_account([day((1800, 0), (-1700, -1700)), day((-1000, -1000))], RULES)
    assert out["result"] == "open"  # ran out of days, still alive
    assert out["balance"] == 49_100.0


def test_timeout_after_max_days():
    out = simulate_account([day((10, 0))] * 40, RULES)
    assert out == {"result": "timeout", "days": 30, "balance": 50_300.0}


def test_monte_carlo_rates_sum_to_100_and_scale_with_contracts():
    rng = np.random.default_rng(0)
    days = [[(float(p), float(min(p, 0) - 50))] for p in rng.normal(150, 600, 28)] + [[(0.0, 0.0)]] * 2
    res = prop_firm_monte_carlo(days, RULES, contracts=[0.5, 1, 3], n_sims=500, seed=1)
    for row in res["by_contracts"]:
        assert row["pass_pct"] + row["fail_pct"] + row["timeout_pct"] == pytest.approx(100.0)
    fail = {r["contracts"]: r["fail_pct"] for r in res["by_contracts"]}
    assert fail[3] > fail[0.5]  # more size, more blow-ups
    assert res["trading_days"] == 30 and res["days_with_trades"] == 28


def test_intraday_trailing_follows_open_profit_that_eod_never_sees():
    steps = [day((0, 0, 1900), (-1700, -1700, 0))]
    eod = PropRules(**{**RULES.__dict__, "daily_loss_limit": None})
    assert simulate_account(steps, eod)["result"] != "fail"
    intraday = PropRules(**{**eod.__dict__, "drawdown_type": "intraday"})
    assert simulate_account(steps, intraday)["result"] == "fail"


def test_static_drawdown_never_moves_up():
    r = PropRules(**{**RULES.__dict__, "daily_loss_limit": None, "drawdown_type": "static", "profit_target": 10_000})
    assert simulate_account([day((2500, 0)), day((-2500, -2500))], r)["result"] != "fail"  # floor stays 48,000
    eod = PropRules(**{**r.__dict__, "drawdown_type": "eod"})
    assert simulate_account([day((2500, 0)), day((-2500, -2500))], eod)["result"] == "fail"  # floor rose to 50,500


def test_lock_stops_the_trailing_floor():
    r = PropRules(**{**RULES.__dict__, "daily_loss_limit": None, "profit_target": 10_000, "trail_stop_offset": 100})
    out = simulate_account([day((3000, 0)), day((-2850, -2850))], r)  # floor locked at 50,100, balance 50,150
    assert out["result"] != "fail"


def test_consistency_rule_delays_the_pass_until_the_best_day_is_small_enough():
    r = PropRules(**{**RULES.__dict__, "daily_loss_limit": None, "consistency_pct": 50})
    out = simulate_account([day((2500, 0)), day((600, 0)), day((1000, 0)), day((1000, 0))], r)
    assert out == {"result": "pass", "days": 4, "balance": 55_100}


def test_min_days_and_hard_daily_loss_limit():
    r = PropRules(**{**RULES.__dict__, "min_days": 2})
    assert simulate_account([day((3000, 0)), day((10, 0))], r)["days"] == 2
    hard = PropRules(**{**RULES.__dict__, "dll_fails": True})
    assert simulate_account([day((-1200, -1200))], hard)["result"] == "fail"
    assert simulate_account([day((-1200, -1200))], RULES)["result"] != "fail"  # soft: only ends the day


def test_prop_scan_ranks_every_plan_and_size_on_the_same_paths():
    from backend.app.core.prop_firm import PLANS, prop_scan
    rng = np.random.default_rng(3)
    days = [[(float(p), min(float(p), 0.0), max(float(p), 0.0))] for p in rng.normal(150, 500, 120)]
    out = prop_scan(days, ["topstep_50k", "apex_eod_50k", "ftmo_growth_50k"], [1, 10], n_sims=200, seed=7)
    assert len(out["rows"]) == 6
    allowed = [r for r in out["rows"] if not r["over_max_contracts"]]
    assert out["rows"][:len(allowed)] == allowed  # sizes above a plan's contract limit rank last
    assert [r["pass_pct"] for r in allowed] == sorted((r["pass_pct"] for r in allowed), reverse=True)
    top = next(r for r in out["rows"] if r["plan"] == "topstep_50k" and r["contracts"] == 10)
    assert top["over_max_contracts"]  # Topstep 50K allows 5 minis
    again = prop_scan(days, ["topstep_50k"], [1], n_sims=200, seed=7)["rows"][0]
    same = next(r for r in out["rows"] if r["plan"] == "topstep_50k" and r["contracts"] == 1)
    assert again["pass_pct"] == same["pass_pct"]  # deterministic for a seed
    for r in out["rows"]:
        assert abs(r["pass_pct"] + r["fail_pct"] + r["timeout_pct"] - 100) < 0.05
        if r["cost_per_pass"] is not None:
            fee = PLANS[r["plan"]]["fee"]
            assert r["cost_per_pass"] >= fee / (r["pass_pct"] / 100) - 0.01
    with pytest.raises(ValueError):
        prop_scan(days, ["nope"], [1])
