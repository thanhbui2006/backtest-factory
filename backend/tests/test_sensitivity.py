"""Sensitivity: nearby parameters and harsher execution assumptions."""
import pytest

from backend.app.core.optimizer import execution_stress, neighborhood, sensitivity
from backend.app.core.strategy_engine import StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.core.templates import SMA_CROSS
from backend.app.data.loader import load_dataset


def test_neighborhood_steps_one_parameter_at_a_time():
    combos = neighborhood({"fast": 20, "slow": 50, "z": 1.0}, {"fast": 5, "z": 0.25}, n=2)
    fast = [c["fast"] for c in combos if c["_varied"] == "fast"]
    assert fast == [10, 15, 20, 25, 30] and all(isinstance(v, int) for v in fast)
    assert all(c["slow"] == 50 for c in combos)  # untouched parameters stay at their value
    assert [c["z"] for c in combos if c["_varied"] == "z"] == [0.5, 0.75, 1.0, 1.25, 1.5]


def test_neighborhood_skips_non_positive_values():
    combos = neighborhood({"fast": 4}, {"fast": 3}, n=2)
    assert [c["fast"] for c in combos] == [1, 4, 7, 10]


def test_execution_stress_never_improves_on_harsher_costs():
    df = load_dataset("BTC_USDT_1h.csv")
    fn, _ = compile_strategy(SMA_CROSS)
    rows = execution_stress(df, fn, StrategySettings(commission_value=0.05, slippage_value=0.02))
    by = {r["scenario"]: r for r in rows}
    assert set(by) == {"baseline", "slippage x2", "slippage x3", "commission x2", "signal delay +1 bar"}
    base = by["baseline"]["net_profit"]
    for name in ("slippage x2", "slippage x3", "commission x2"):
        assert by[name]["net_profit"] < base
    assert by["slippage x3"]["net_profit"] < by["slippage x2"]["net_profit"]


def test_sensitivity_reports_each_parameter_and_plateau_score():
    res = sensitivity(("BTC_USDT_1h.csv", "raw", None, None), SMA_CROSS, StrategySettings(),
                      {"fast_period": 5, "slow_period": 10}, n=1, workers=2)
    assert set(res["parameters"]) == {"fast_period", "slow_period"}
    rows = res["parameters"]["fast_period"]
    assert [r["value"] for r in rows] == [15, 20, 25] and sum(r["is_current"] for r in rows) == 1
    assert 0.0 <= res["profitable_neighbors_pct"] <= 100.0


def test_neighborhood_keeps_negative_levels_on_their_side_of_zero():
    combos = neighborhood({"period": 14, "low_level": -80}, {"low_level": 20}, n=3)
    assert sorted(c["low_level"] for c in combos) == [-140, -120, -100, -80, -60, -40, -20]  # +0 dropped, never positive
    zero = neighborhood({"offset": 0.0}, {"offset": 0.5}, n=1)
    assert [c["offset"] for c in zero] == [-0.5, 0.0, 0.5]                                 # default 0: both sides


def test_grid_sweeps_negative_ranges_and_rejects_reversed_ones():
    import pytest
    from backend.app.core.optimizer import build_grid
    combos = build_grid({"low_level": {"start": -120, "stop": -40, "step": 20}}, {"low_level": -80, "period": 14})
    assert [c["low_level"] for c in combos] == [-120, -100, -80, -60, -40]
    with pytest.raises(ValueError, match="start .* is above stop"):
        build_grid({"low_level": {"start": 1, "stop": -40, "step": 20}}, {"low_level": -80})


def test_walk_forward_counts_skipped_windows_and_uses_returns():
    from backend.app.core.optimizer import WalkForwardConfig, _summarize
    m = lambda net, cap: {"net_profit": net, "profit_factor": 1.5, "total_trades": 40, "max_drawdown_pct": 5.0,
                          "final_capital": cap}
    run = lambda k, best, oos=None, cap=None: {"run": k, "is_start": "2020-01-01", "is_end": "2021-01-01",
                                               "oos_end": "2021-04-01", "best": best,
                                               **({"oos": {"metrics": oos}, "oos_start_capital": cap} if oos else {"oos": None})}
    cfg = WalkForwardConfig(is_days=366, oos_days=91)
    runs = [run(1, {"params": {}, "metrics": m(1000, 11000)}, m(500, 10500), 10000),
            run(2, None),                                                     # nothing qualified: a 0, not a gap
            run(3, {"params": {}, "metrics": m(1000, 11000)}, m(525, 11025), 10500)]
    out = _summarize(runs, cfg, 10000, 4)
    prof = next(c for c in out["checks"] if c["name"].startswith("Profitable"))
    assert prof["actual"] == pytest.approx(66.67, abs=0.01)                   # 2 of 3 windows, not 2 of 2
    # both OOS runs returned 5% of their starting capital over their real 90 days (2021-01-01 -> 2021-04-01);
    # IS returned 10% over 366 days; the skipped window earned 0, so it counts in the OOS mean (2 of 3 windows)
    assert out["wfe_pct"] == pytest.approx(2 / 3 * 0.05 * 365 / 90 / (0.1 * 365 / 366) * 100, abs=0.01)
