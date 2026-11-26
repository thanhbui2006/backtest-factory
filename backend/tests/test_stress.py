"""SPP, top-winner removal, best-of-N random benchmark, execution Monte Carlo, custom fitness, WFM block rule."""
import math

import numpy as np
import pytest

from backend.app.core import stress as S
from backend.app.core.strategy_engine import StrategySettings
from backend.tests.test_strategy_engine import make_df


def _t(pnl, roe=None, side="BUY"):
    return {"pnl": pnl, "return_on_equity_pct": pnl / 1000 if roe is None else roe, "open": False, "side": side}


# ---------------------------------------------------------------- SPP
def test_spp_quantiles_over_whole_grid():
    rows = [{"net_profit": float(v), "sharpe_ratio": v / 100, "profit_factor": None if v == 0 else 1 + v / 100,
             "max_drawdown_pct": 10.0, "total_trades": 50} for v in range(-50, 51)]  # 101 cells, median 0
    out = S.spp(rows)
    net = out["metrics"]["net_profit"]
    assert net["p50"] == 0.0 and net["p5"] == -45.0 and net["p25"] == -25.0 and net["best"] == 50.0
    assert out["cells"] == 101 and out["profitable_pct"] == round(50 / 101 * 100, 2)
    assert out["metrics"]["profit_factor"]["n"] == 100  # undefined PF left out, not counted as 0


# ---------------------------------------------------------------- top-winner removal
def test_trade_removal_ranks_by_return_and_rebuilds():
    trades = [_t(p) for p in [500, 100, 100, -50, -50, 20, 20, 20, -10, -10]]
    out = S.trade_removal(trades, compounding=False)
    row = {r["removed"]: r for r in out["rows"]}
    assert row["top 1 trade"]["net_profit"] == 640 - 500
    assert row["top 3 trades"]["net_profit"] == 640 - 700
    assert out["top_trade_share_pct"] == round(500 / 640 * 100, 2)
    assert row["top 10%"]["trades_removed"] == 1  # ceil(10% of 10)


def test_trade_removal_compounding_uses_returns():
    trades = [_t(0, roe=10.0), _t(0, roe=10.0), _t(0, roe=-5.0), _t(0, roe=0.0), _t(0, roe=0.0)]
    out = S.trade_removal(trades, compounding=True, capital=1000.0)
    one = next(r for r in out["rows"] if r["removed"] == "top 1 trade")
    assert one["net_profit"] == pytest.approx(1000 * (1.1 * 0.95) - 1000, abs=0.01)


# ---------------------------------------------------------------- best of N random
def test_best_of_n_formula():
    rnd = {"nets": list(range(100)), "actual_net": 80.0, "random_median": 49.5}  # 20 of 100 rivals >= 80
    one = S.best_of_n(rnd, 1)
    assert one["tail"] == "empirical"
    assert one["p_single"] == pytest.approx(21 / 101, abs=1e-4) and one["p_value"] == one["p_single"]
    ten = S.best_of_n(rnd, 10)
    assert ten["p_value"] == pytest.approx(1 - (1 - 21 / 101) ** 10, abs=1e-4)
    assert ten["best_of_n_median"] > one["best_of_n_median"]
    assert S.best_of_n(None, 5) is None


def test_best_of_n_matches_simulated_max():
    # check the 1 - F^N identity against brute force: N independent rivals from the same null, many repetitions
    rng = np.random.default_rng(0)
    pool = rng.normal(size=4000)
    a = 1.5
    sim = np.mean([rng.choice(pool, size=8).max() >= a for _ in range(20000)])
    p = S.best_of_n({"nets": pool.tolist(), "actual_net": a, "random_median": 0.0}, 8)["p_value"]
    assert p == pytest.approx(sim, abs=0.01)


# ---------------------------------------------------------------- execution Monte Carlo
def test_execution_mc_reports_confidence_and_rule():
    df = make_df(100 + np.sin(np.arange(300) / 5) * 5)
    code_fn = lambda d, fast=5: np.where(d["close"].diff(fast).fillna(0) > 0, 1.0, -1.0)
    code_fn.parameters = {"fast": 5}
    s = StrategySettings(slippage_type="ticks", slippage_value=1, tick_size=0.01, commission_value=1.0,
                         order_size_type="fixed", order_size=1)
    out = S.execution_mc(df, code_fn, s, sims=40, seed=3)
    assert out["sims"] == 40 and set(out["net_profit"]) >= {"p5", "p50", "p95"}
    conf = {r["confidence"]: r["net_profit"] for r in out["confidence"]}
    assert conf[95] <= conf[50]
    assert out["net_profit"]["p5"] <= out["original"]["net_profit"] + 1e-9 or out["skip_p"] == 0
    assert isinstance(out["pass"], bool)


def test_jitter_keeps_int_and_bounds():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = S.jitter_params({"n": 20, "x": 1.5, "flag": True, "name": "a"}, 0.1, rng)
        assert isinstance(p["n"], int) and 18 <= p["n"] <= 22
        assert 1.35 <= p["x"] <= 1.65 and p["flag"] is True and p["name"] == "a"


# ---------------------------------------------------------------- custom fitness
def test_custom_metric_safe_eval():
    m = {"net_profit": 1000.0, "max_drawdown": 250.0, "total_trades": 40}
    assert S.eval_metric("net_profit / max_drawdown * min(1, total_trades / 100)", m) == pytest.approx(1.6)
    assert S.eval_metric("sqrt(total_trades) if total_trades > 30 else 0", m) == pytest.approx(math.sqrt(40))
    for bad in ("__import__('os')", "net_profit.__class__", "open('x')", "[1,2]", "lambda: 1"):
        with pytest.raises(ValueError):
            S.check_metric(bad)
    assert S.eval_metric("net_profit / max_drawdown", {"net_profit": 1.0, "max_drawdown": 0.0}) == -math.inf


# ---------------------------------------------------------------- WFM
def test_wfm_block_rule():
    grid = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=bool)  # 8/9 in the top-left block
    out = S.matrix_block(grid)
    assert out["best_block_passes"] == 8 and out["centre"] == (1, 1)
    assert S.matrix_block(np.eye(4, dtype=bool))["best_block_passes"] == 3


def test_wfm_window_sizes_cover_span():
    is_d, oos_d = S.wfm_windows(total_days=1000, runs=5, oos_pct=20)
    assert is_d + 5 * oos_d == pytest.approx(1000, abs=2)
    assert oos_d / (is_d + oos_d) == pytest.approx(0.2, abs=0.01)


# ---------------------------------------------------------------- end to end on real data
DS = ("BTC_USDT_1h.csv", "raw", None, None)
RANGES = {"fast_period": {"start": 10, "stop": 20, "step": 10}, "slow_period": {"start": 40, "stop": 60, "step": 20}}


def test_grid_reports_spp_and_takes_custom_fitness():
    from backend.app.core.optimizer import optimize
    from backend.app.core.templates import SMA_CROSS
    g = optimize(DS, SMA_CROSS, StrategySettings(), RANGES, fitness="custom:net_profit / max(max_drawdown, 1)",
                 min_trades=1, workers=1)
    assert g["spp"]["cells"] == 4 and "p50" in g["spp"]["metrics"]["net_profit"]
    vals = [r["metrics"]["net_profit"] / max(r["metrics"]["max_drawdown"], 1) for r in g["results"] if r["qualified"]]
    assert vals == sorted(vals, reverse=True)
    with pytest.raises(ValueError):
        optimize(DS, SMA_CROSS, StrategySettings(), RANGES, fitness="custom:__import__('os')", workers=1)


def test_walk_forward_matrix_end_to_end():
    from backend.app.core.optimizer import RobustnessCriteria, WalkForwardConfig, walk_forward_matrix
    from backend.app.core.templates import SMA_CROSS
    cfg = WalkForwardConfig(min_is_trades=1, criteria=RobustnessCriteria(min_trades_per_oos_run=None))
    out = walk_forward_matrix(DS, SMA_CROSS, StrategySettings(), RANGES, cfg, runs_list=(3, 4, 5), oos_list=(15, 20, 25),
                              workers=1)
    assert len(out["cells"]) == 9 and out["centre"] == (1, 1)
    assert out["recommended"] == {"runs": 4, "oos_pct": 20}
    assert all(c["windows"] >= 1 for c in out["cells"])
    assert isinstance(out["passed"], bool) and 0 <= out["best_block_passes"] <= 9


def test_stress_and_robustness_api():
    from starlette.testclient import TestClient
    from backend.app.main import app
    from backend.app.core.templates import DEFAULT_STRATEGY_CODE
    c = TestClient(app)
    body = {"filename": "BTC_USDT_1h.csv", "strategy_code": DEFAULT_STRATEGY_CODE, "initial_capital": 10000.0,
            "commission_type": "percent", "commission_value": 0.05, "slippage_type": "percent", "slippage_value": 0.02,
            "sims": 20, "reps": 50, "n_random": 5, "min_trades": 5}
    r = c.post("/api/optimize/stress", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["execution_mc"]["sims"] == 20 and out["best_of_random"]["n_strategies"] == 5
    assert out["trade_removal"]["rows"] and "resolved_pct" in out["fill_coverage"]
    r = c.post("/api/optimize/robustness", json=body)
    assert r.status_code == 200, r.text
    names = [x["name"] for x in r.json()["checks"]]
    assert "Execution / parameter Monte Carlo" in names


# ---------------------------------------------------------------- calibration round
def test_best_of_n_uses_normal_tail_when_sparse():
    rng = np.random.default_rng(1)
    nets = rng.normal(0, 100, 300)
    out = S.best_of_n({"nets": nets.tolist(), "actual_net": 400.0, "random_median": 0.0}, 50)  # 4 sigma, k = 0
    from scipy.stats import norm
    p1 = norm.sf((400 - nets.mean()) / nets.std(ddof=1))
    assert out["tail"] == "normal" and out["p_single"] == pytest.approx(p1, rel=1e-3)
    assert out["p_value"] == pytest.approx(1 - (1 - p1) ** 50, rel=1e-3)
    assert out["p_value"] < 0.05  # the empirical floor (1 - (300/301)^50 = 0.15) would make this untestable
    dense = S.best_of_n({"nets": nets.tolist(), "actual_net": 0.0, "random_median": 0.0}, 1)
    assert dense["tail"] == "empirical"


def test_jitter_only_listed_keys():
    rng = np.random.default_rng(0)
    p = S.jitter_params({"n": 20, "tick": 0.25}, 0.1, rng, keys={"n"})
    assert p["tick"] == 0.25


def test_harmonic_mean_p():
    assert S.harmonic_mean_p([0.01, 0.01]) == pytest.approx(0.01)
    assert S.harmonic_mean_p([0.01, 1.0]) == pytest.approx(2 / 101)
    assert S.harmonic_mean_p([None, 0.2]) == pytest.approx(0.2)
    assert S.harmonic_mean_p([]) is None


def test_edge_evidence_deflates_with_trials():
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.01, 500)  # daily Sharpe 0.1, about 1.6 annualized
    equity = 1e5 * np.cumprod(1 + r)
    import pandas as pd
    td = pd.bdate_range("2020-01-01", periods=500).strftime("%Y%m%d").astype(int).to_numpy()
    one = S.edge_evidence(equity, td, 1e5, 1)
    many = S.edge_evidence(equity, td, 1e5, 1000)
    assert one["dsr_pct"] > many["dsr_pct"] and one["sr0_ann"] == 0.0 and many["sr0_ann"] > 0
    from backend.app.core.metrics import probabilistic_sharpe
    assert one["dsr_pct"] == pytest.approx(probabilistic_sharpe(np.diff(np.concatenate(([1e5], equity))) /
                                                                np.concatenate(([1e5], equity[:-1]))) * 100, abs=0.05)
    both = S.edge_evidence(equity, td, 1e5, 1000, {"p_value": 0.01})
    assert both["p_combined"] == pytest.approx(S.harmonic_mean_p([both["p_dsr"], 0.01]))


def test_walk_forward_matrix_refuses_huge_job(monkeypatch):
    """3,125 combos x 140 windows ran for hours on 5m data: refuse before starting, with the estimate."""
    from backend.app.core import optimizer as O
    from backend.app.core.templates import SMA_CROSS
    monkeypatch.setattr(O, "MAX_MATRIX_BACKTESTS", 10)
    cfg = O.WalkForwardConfig(min_is_trades=1)
    with pytest.raises(ValueError, match="backtests"):
        O.walk_forward_matrix(DS, SMA_CROSS, StrategySettings(), RANGES, cfg, runs_list=(3, 4, 5),
                              oos_list=(15, 20, 25), workers=1)
