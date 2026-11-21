"""Multi-asset comparison and plateau search."""
import math

import pytest

import numpy as np

from backend.app.core.robustness import common_range, multi_asset, plateau
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.core.templates import SMA_CROSS
from backend.app.data.loader import load_dataset

FILES = ["BTC_USDT_1h.csv", "ETH_USDT_1h.csv"]
RANGES = {"fast_period": {"start": 5, "stop": 25, "step": 10}, "slow_period": {"start": 40, "stop": 80, "step": 20}}


def test_plateau_prefers_broad_region_over_isolated_peak():
    s = np.full((7, 7), 1.0)
    s[0, 0] = 5.0                 # isolated spike: its neighbours are 1.0
    s[3:7, 3:7] = 2.0             # broad region
    s[5, 5] = 2.2
    p = plateau(s, 0.35)          # needs neighbour min >= 0.35 * 5 = 1.75
    assert p["found"] and p["centre_index"] == [5, 5] and p["centre_neighbour_min"] == 2.0
    assert p["size"] == 9         # cells whose whole 3x3 window lies in the 2.0 block (edges reuse themselves)


def test_plateau_rejects_unprofitable_and_empty_grids():
    assert not plateau(np.full((3, 3), -math.inf), 0.7)["found"]
    assert not plateau(np.full((3, 3), -0.5), 0.7)["found"]


def test_multi_asset_cells_equal_direct_runs_and_worst_is_min():
    settings = StrategySettings(direction="long_short")
    res = multi_asset(FILES, SMA_CROSS, settings, RANGES, "raw", fitness="sharpe_ratio", min_trades=1,
                      plateau_frac=0.5, workers=2)
    lo, hi = common_range(FILES, "raw", None, None)
    assert (res["start"], res["end"]) == (lo, hi)
    fn, _ = compile_strategy(SMA_CROSS)
    for row in res["grid"]:
        params = dict(zip(res["params"], row[:2]))
        direct = []
        for f in FILES:
            df = load_dataset(f, "raw", lo, hi)
            m = StrategyEngine(settings).run(df, fn(df.copy(), **params))["metrics"]
            direct.append(m["sharpe_ratio"] if m["total_trades"] >= 1 else None)
        assert row[4:] == [None if d is None else round(d, 4) for d in direct]
        valid = [d for d in row[4:] if d is not None]
        assert row[2] == (min(valid) if len(valid) == 2 else None)
    assert len(res["assets"]) == 2 and res["assets"][0]["default"]["total_trades"] > 0


# ---------------------------------------------------------------- RAS, cost, shift, noise, random, scorecard
from backend.app.core.metrics import ras_sharpe  # noqa: E402
from backend.app.core.robustness import (breakeven_cost, noise_test, random_entries, timeframe_shift,  # noqa: E402
                                         validate)


def test_ras_bound_matches_formula_and_sees_correlation():
    rng = np.random.default_rng(1)
    t = 2000
    base = rng.normal(0.05, 1, t)
    same = np.column_stack([base] * 20)                       # 20 identical candidates
    indep = rng.normal(0.05, 1, (t, 20))
    r_same, r_ind = ras_sharpe(same, seed=3), ras_sharpe(indep, seed=3)
    assert r_same["rademacher"] < r_ind["rademacher"]        # correlated class: smaller complexity charge
    x = base / np.sqrt((base * base).mean())
    err = 3 * np.sqrt(2 * np.log(2 / 0.05) / t) + np.sqrt(2 * np.log(2 * 20 / 0.05) / t)
    assert abs(r_same["estimation_error"] - round(err, 6)) < 1e-9
    th = x.mean() - 2 * r_same["rademacher"] - err
    want = th / np.sqrt(1 - th * th) * np.sqrt(252)            # mean/RMS -> Sharpe (mean/std)
    assert abs(r_same["lower_bound_ann"] - round(want, 4)) < 1e-3
    assert ras_sharpe(rng.normal(0, 1, (t, 50)))["lower_bound_ann"] < 0  # pure noise is never provably positive


def _sma():
    fn, _ = compile_strategy(SMA_CROSS)
    df = load_dataset("BTC_USDT_1h.csv")
    return fn, df, fn(df.copy())


FIXED = dict(StrategySettings(direction="long_short", order_size_type="fixed", order_size=1,
                              commission_type="cash_per_contract", commission_value=5.0,
                              slippage_type="ticks", slippage_value=2, tick_size=0.01).to_dict())


def test_breakeven_cost_is_exact_for_fixed_size():
    fn, df, sig = _sma()
    c = breakeven_cost(df, sig, FIXED)
    # at exactly the break-even commission per round turn (split per side), closed net is zero
    per_side = c["breakeven_per_rt"] / 2
    m = StrategyEngine(StrategySettings(**dict(FIXED, commission_value=per_side, slippage_value=0))).run(df, sig)
    closed = [t for t in m["trades"] if not t["open"]]
    assert abs(sum(t["pnl"] for t in closed)) <= 0.005 * len(closed) + 1e-6  # each trade's P&L is rounded to the cent
    assert c["exact"] and abs(c["gross_net"] - c["net"] - c["cost_per_rt"] * c["contracts"]) < 0.01


def test_shift_zero_is_the_normal_load_and_shifts_move_bars():
    a = load_dataset("BTC_USDT_1h.csv", "4h")
    b = load_dataset("BTC_USDT_1h.csv", "4h", shift_min=0)
    assert a.equals(b)
    c = load_dataset("BTC_USDT_1h.csv", "4h", shift_min=60)
    assert (c["dt"].dt.hour % 4 == 1).all() and c["volume"].sum() == a["volume"].sum()
    fn, _ = compile_strategy(SMA_CROSS)
    rows = timeframe_shift(("BTC_USDT_1h.csv", "4h", None, None), fn, FIXED)
    assert [r["shift_min"] for r in rows] == [0, 60, 120, 180]
    assert timeframe_shift(("BTC_USDT_1h.csv", "raw", None, None), fn, FIXED) is None


def test_noise_is_reproducible_and_zero_noise_equals_base():
    fn, df, sig = _sma()
    a, b = noise_test(df, fn, FIXED, sims=3, seed=7), noise_test(df, fn, FIXED, sims=3, seed=7)
    assert a["nets"] == b["nets"]
    base = StrategyEngine(StrategySettings(**FIXED)).run(df, sig)["metrics"]["net_profit"]
    assert noise_test(df, fn, FIXED, sims=2, frac=0.0)["nets"] == [round(base, 2)] * 2


def test_random_entries_keep_count_side_and_exposure():
    fn, df, sig = _sma()
    out = StrategyEngine(StrategySettings(**FIXED)).run(df, sig)
    r = random_entries(df, sig, out["trades"], FIXED, sims=20, seed=1)
    assert r["sims"] == 20 and 0 < r["p_value"] <= 1
    assert r["actual_net"] == round(sum(t["pnl"] for t in out["trades"] if not t["open"]), 2)
    assert r["p_value"] == round((sum(v >= r["actual_net"] for v in r["nets"]) + 1) / 21, 4)


def test_validate_scorecard_and_lockbox_counting():
    s = StrategySettings(**FIXED)
    r1 = validate("BTC_USDT_1h.csv", "raw", None, None, SMA_CROSS, s, 10, "2024-02-15", noise_sims=3, random_sims=10)
    assert r1["verdict"] in ("PASS", "WEAK", "FAIL") and r1["lockbox"]["opened"] == 1
    assert r1["research"]["end"] < r1["lockbox"]["start"]
    hard = any(c["hard"] and c["pass"] is False for c in r1["checks"])
    soft = sum(not c["hard"] and c["pass"] is False for c in r1["checks"])
    assert r1["verdict"] == ("FAIL" if hard or soft >= 3 else "WEAK" if soft else "PASS")
    # new parameter values do not reset the lockbox count
    r2 = validate("BTC_USDT_1h.csv", "raw", None, None, SMA_CROSS.replace("fast_period=20", "fast_period=10"), s, 10,
                  "2024-02-15", noise_sims=2, random_sims=5)
    assert r2["lockbox"]["opened"] == 2


def test_plateau_scores_are_measured_from_break_even():
    from backend.app.core.robustness import _score
    m = lambda pf, sr=0.5: {"total_trades": 100, "profit_factor": pf, "net_profit": 1.0 if pf is None or pf > 1 else -1.0,
                            "sharpe_ratio": sr}
    assert _score(m(0.9), "profit_factor", 30) == pytest.approx(-0.1)      # a losing cell scores below 0
    assert _score(m(1.3), "profit_factor", 30) == pytest.approx(0.3)
    assert _score(m(None), "profit_factor", 30) == 9.0                       # no losing trade: capped at PF 10
    assert _score(m(1.3, 0.8), "sharpe_ratio", 30) == 0.8
    # PF 1.3 peak with 70% plateau: a 0.91-PF cell must not qualify any more (0.7 * 0.3 = 0.21 above break-even)
    s = np.array([[0.3, 0.25, 0.22], [0.25, 0.24, 0.22], [-0.09, -0.09, -0.09]])
    p = plateau(s, 0.7)
    assert p["found"] and not p["region"][2].any()
