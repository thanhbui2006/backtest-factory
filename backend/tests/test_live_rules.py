"""Live-trading rules: live stop at a multiple of the backtest MDD,
and the three criteria for replacing a live version with an upgrade (excess alpha, MDD of excess alpha, return)."""
import numpy as np

from backend.app.core.monte_carlo import _stop_rule
from backend.app.core.runs import upgrade_check


def test_stop_rule_false_alarm_rate():
    dds = list(np.linspace(1, 30, 100))  # simulated MDDs of the same strategy under reshuffled luck
    out = _stop_rule(dds, real_dd=10.0)
    assert out["stop_at_pct"] == 15.0                      # 150% of the backtest MDD
    assert abs(out["false_alarm_pct"] - 52.0) < 1e-9       # 52 of 100 healthy paths go past 15%
    assert out["mc_p95_pct"] == round(float(np.percentile(dds, 95)), 3)
    assert out["advice"] == "mc_p95"                       # 1.5x would stop a healthy strategy too often


def test_stop_rule_degenerate():
    assert _stop_rule([], 5.0) is None
    assert _stop_rule([1.0, 2.0], 0.0) is None


def _daily(days, rets, cap=100.0):
    eq = cap * np.cumprod(1 + np.asarray(rets))
    return {"days": days, "equity": eq.tolist()}


def test_upgrade_passes_when_b_beats_a_steadily():
    rng = np.random.default_rng(0)
    days = list(range(20200101, 20200101 + 200))
    a = rng.normal(0.0005, 0.01, 200)
    b = a + 0.0004  # same trades, a small steady edge on top
    out = upgrade_check(_daily(days, a), 100.0, _daily(days, b), 100.0)
    assert out["common_days"] == 200
    assert out["excess_total_pct"] > 0 and out["excess_second_half_pct"] > 0
    assert out["win_day_pct"] == 100.0
    assert out["excess_mdd_pct"] == 0.0
    assert out["pass"] is True


def test_upgrade_fails_on_negative_excess():
    rng = np.random.default_rng(1)
    days = list(range(20200101, 20200101 + 200))
    a = rng.normal(0.0005, 0.01, 200)
    b = a - 0.0003
    out = upgrade_check(_daily(days, a), 100.0, _daily(days, b), 100.0)
    assert out["pass"] is False
    assert out["criteria"][0]["pass"] is False


def test_upgrade_needs_common_days():
    assert upgrade_check(_daily([1, 2], [0.0, 0.0]), 100.0, _daily([3, 4], [0.0, 0.0]), 100.0) is None
