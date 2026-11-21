"""One test per defect found in the full code audit. Each failed before its fix."""
import json

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from backend.app.core.monte_carlo import run_monte_carlo
from backend.app.core.optimizer import WalkForwardConfig, _summarize, news_search, optimize, stop_target_grid, walk_forward
from backend.app.core.overlay import _Fine, build_fills
from backend.app.core.robustness import _lockbox_ok, multi_asset, validate
from backend.app.core.signal_lab import scan
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.core.templates import SMA_CROSS
from backend.app.data.loader import intrabar_paths, load_dataset
from backend.app.main import app

BROKEN = "def generate_signals(df, x=1):\n    raise RuntimeError('boom in strategy')\n"
RANGE = {"x": {"start": 1, "stop": 2, "step": 1}}
DS = ("BTC_USDT_1h.csv", "raw", None, None)


def _bars(close):
    c = np.asarray(close, dtype=float)
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 10.0,
                         "timestamp": [str(i) for i in range(len(c))], "unix_time": np.arange(len(c)) * 60})


FIXED = dict(order_size_type="fixed", order_size=1, commission_type="cash_per_contract", commission_value=1.0,
             slippage_type="ticks", slippage_value=1, tick_size=0.25, point_value=10.0, initial_capital=1e5)


def _wf_run(k, metrics=None, cap=1e4):
    best = {"params": {}, "metrics": {"net_profit": 100.0}}
    row = {"run": k, "is_start": "2020-01-01", "is_end": "2021-01-01", "oos_end": "2021-04-01", "best": best}
    return {**row, "oos": {"metrics": metrics}, "oos_start_capital": cap} if metrics else {**row, "best": None, "oos": None}


def test_wfo_profit_factor_of_a_losing_window_is_zero_not_ten():
    m = {"net_profit": -50.0, "profit_factor": 0.0, "total_trades": 40, "max_drawdown_pct": 1.0, "final_capital": 9950.0}
    out = _summarize([_wf_run(1, m)], WalkForwardConfig(), 1e4, 1)
    assert next(c for c in out["checks"] if "profit factor" in c["name"])["actual"] == 0.0


def test_wfo_window_without_trades_does_not_count_as_profit_factor_ten():
    flat = {"net_profit": 0.0, "profit_factor": None, "total_trades": 0, "max_drawdown_pct": 0.0, "final_capital": 1e4}
    good = {"net_profit": 50.0, "profit_factor": 1.2, "total_trades": 40, "max_drawdown_pct": 1.0, "final_capital": 1e4}
    out = _summarize([_wf_run(1, flat), _wf_run(2, good)], WalkForwardConfig(), 1e4, 1)
    assert next(c for c in out["checks"] if "profit factor" in c["name"])["actual"] == 1.2


def test_wfo_skipped_window_fails_the_trades_per_window_check():
    good = {"net_profit": 50.0, "profit_factor": 1.2, "total_trades": 40, "max_drawdown_pct": 1.0, "final_capital": 1e4}
    out = _summarize([_wf_run(1, good), _wf_run(2)], WalkForwardConfig(), 1e4, 1)
    assert next(c for c in out["checks"] if c["name"].startswith("Min trades"))["actual"] == 0


def test_wfo_stops_trading_after_the_account_is_gone():
    s = StrategySettings(direction="long_short", order_size_type="fixed", order_size=50, point_value=50.0,
                         initial_capital=100.0, commission_value=0, slippage_value=0)
    code = SMA_CROSS.replace("fast_period=20", "fast_period=5").replace("slow_period=50", "slow_period=10")
    out = walk_forward(DS, code, s, {"fast_period": {"start": 5, "stop": 6, "step": 1}},
                       WalkForwardConfig(is_days=10, oos_days=5, min_is_trades=0), workers=1)
    assert out["skipped_runs"] > 0                      # windows after the ruin are not traded on negative capital


def test_fixed_contracts_trade_on_negative_back_adjusted_prices():
    close = -20 + np.arange(40) * 0.5
    s = StrategySettings(**FIXED, direction="long_only")
    sig = np.zeros(40)
    sig[5:15] = 1
    t = StrategyEngine(s).run(_bars(close), sig)["trades"][0]
    gross = (close[15 + 1] - 0.25 - (close[6] + 0.25)) * 10
    assert t["pnl"] == pytest.approx(gross - 2.0)       # the P&L of a fixed contract depends only on price differences


@pytest.mark.parametrize("bad", [dict(order_size_type="percent_of_equity", order_size=100),
                                 dict(commission_type="percent", commission_value=0.05),
                                 dict(slippage_type="percent", slippage_value=0.02),
                                 dict(stop_loss_pct=1.0, stop_basis="price"), dict(trailing_stop_pct=1.0)])
def test_percent_rules_refuse_non_positive_prices_instead_of_inventing_results(bad):
    s = StrategySettings(**{**FIXED, **bad})
    with pytest.raises(ValueError, match="prices <= 0"):
        StrategyEngine(s).run(_bars(-20 + np.arange(40) * 0.5), np.ones(40))


def test_trade_percentages_survive_an_entry_price_of_exactly_zero():
    close = np.arange(-10.0, 10.0)
    sig = np.zeros(20)
    sig[9:12] = 1                                       # filled at bar 10, whose open is 0
    t = StrategyEngine(StrategySettings(**{**FIXED, "slippage_value": 0})).run(_bars(close), sig)["trades"][0]
    assert t["entry_price"] == 0 and t["pnl_pct"] == 0.0 and t["mae_pct"] == 0.0


def test_buy_and_hold_is_not_invented_on_non_positive_prices():
    m = StrategyEngine(StrategySettings(**FIXED)).run(_bars(-20 + np.arange(40) * 0.5), np.zeros(40))["metrics"]
    assert m["benchmark_return_pct"] is None and m["strategy_outperformance_pct"] is None


def test_monte_carlo_refuses_synthetic_markets_on_non_positive_prices():
    fn, _ = compile_strategy("def generate_signals(df):\n    return np.zeros(len(df))\n")
    df = _bars(-20 + np.arange(40) * 0.5)
    with pytest.raises(ValueError, match="prices <= 0"):
        run_monte_carlo(df, fn, StrategySettings(**FIXED), method="gbm", n_sims=10)


def test_scorecard_uses_the_bar_magnifier_like_the_backtest():
    s = StrategySettings(direction="long_short", stop_loss_pct=1.0, take_profit_pct=1.0, bar_magnifier=True,
                         commission_value=0.01, slippage_value=0.0)
    code = SMA_CROSS.replace("fast_period=20", "fast_period=3").replace("slow_period=50", "slow_period=8")
    fn, _ = compile_strategy(code)
    df = load_dataset("BTC_USDT_1h.csv", "1D")
    sig = fn(df.copy())
    with_mag = StrategyEngine(s).run(df, sig, intrabar_paths("BTC_USDT_1h.csv", df))["metrics"]["net_profit"]
    plain = StrategyEngine(s).run(df, sig)["metrics"]["net_profit"]
    assert with_mag != plain                            # otherwise this test proves nothing
    r = validate("BTC_USDT_1h.csv", "1D", None, None, code, s, 1, None, noise_sims=2, random_sims=5)
    assert r["research"]["net_profit"] == with_mag


def test_lockbox_without_losing_trades_is_profitable_not_a_failure():
    assert _lockbox_ok({"net_profit": 10.0, "profit_factor": None}) is True
    assert _lockbox_ok({"net_profit": -1.0, "profit_factor": 0.5}) is False


def test_zero_costs_are_explained_in_the_scorecard():
    s = StrategySettings(direction="long_short", commission_value=0, slippage_value=0)
    r = validate("BTC_USDT_1h.csv", "raw", None, None, SMA_CROSS, s, 1, None, noise_sims=2, random_sims=5)
    assert "no costs" in next(c for c in r["checks"] if "costs" in c["name"])["detail"]


def test_multi_asset_counts_its_trials():
    from backend.app.core import trials
    multi_asset(["BTC_USDT_1h.csv", "ETH_USDT_1h.csv"], SMA_CROSS, StrategySettings(direction="long_short"),
                {"fast_period": {"start": 5, "stop": 15, "step": 5}}, "raw", fitness="sharpe_ratio", min_trades=1, workers=1)
    assert trials.record(SMA_CROSS, ("BTC_USDT_1h.csv", "raw", None, None), "probe", 0)["by_tool"]["multi-asset"] == 3


def test_overlay_uses_the_true_bar_start_on_relabelled_daily_bars():
    # CME daily bar: labelled 00:00 of the trade date, but it really opens at 18:00 the evening before
    starts = pd.to_datetime(["2024-01-01 18:00", "2024-01-02 18:00", "2024-01-03 18:00"])
    main = pd.DataFrame({"unix_time": ((starts + pd.Timedelta(hours=6)) - pd.Timestamp(0)) // pd.Timedelta(seconds=1),
                         "bar_start": starts, "open": [100.0, 110.0, 120.0], "high": [105.0, 115.0, 125.0],
                         "low": [95.0, 105.0, 115.0], "close": [110.0, 120.0, 130.0]})
    t = np.array([(starts[1] + pd.Timedelta(minutes=k) - pd.Timestamp(0)) // pd.Timedelta(seconds=1) for k in range(5)])
    fine = _Fine(pd.DataFrame({"unix_time": t, "open": [110.0, 109.0, 108.0, 107.0, 106.0], "close": [109.0, 108.0, 107.0, 106.0, 105.0],
                               "high": 110.0, "low": 105.0, "trade_day": 20240103}))
    fills, recs = build_fills(main, fine, np.array([1.0, 1.0, 1.0]), {"mode": "pullback", "n": 1, "max_wait": 4, "apply": "both"}, 0.25)
    assert fills[0][0] == 1 and fills[0][2] == 109.0    # after one down minute inside bar 1, not hours later


def test_signal_lab_stays_json_safe_when_a_signal_has_no_variance():
    c = 100.0 + np.arange(200) * 0.25
    df = pd.DataFrame({"open": c - 0.25, "high": c, "low": c - 0.25, "close": c, "volume": 1.0, "trade_day": 1})
    json.dumps(scan(df, 0.25, 1.0, horizons=(1,)), allow_nan=False)


@pytest.mark.parametrize("call", [
    lambda s: optimize(DS, BROKEN, s, RANGE, holdout_pct=0, workers=1),
    lambda s: walk_forward(DS, BROKEN, s, RANGE, WalkForwardConfig(is_days=20, oos_days=10), workers=1),
    lambda s: news_search(DS, BROKEN, s, events=["cpi"], workers=1),
    lambda s: stop_target_grid(DS, BROKEN, s, [0.0], [0.0], workers=1),
    lambda s: multi_asset(["BTC_USDT_1h.csv", "ETH_USDT_1h.csv"], BROKEN, s, RANGE, "raw", workers=1),
])
def test_a_strategy_failing_everywhere_reports_its_own_error(call):
    with pytest.raises(ValueError, match="boom in strategy"):
        call(StrategySettings())


def test_local_only_server_refuses_foreign_sites_and_hosts():
    c = TestClient(app)
    r = c.options("/api/backtest/run", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers    # another site must not be able to run code here
    assert c.get("/api/data/files", headers={"Host": "evil.example"}).status_code == 400
    assert c.get("/api/data/files", headers={"Host": "localhost:8000"}).status_code == 200


def test_engine_rule_errors_are_client_errors():
    body = {"filename": "BTC_USDT_1h.csv", "strategy_code": "def generate_signals(df):\n    return np.full(len(df), 0.5)\n"}
    assert TestClient(app).post("/api/backtest/run", json=body).status_code == 400


def test_job_with_an_unserializable_result_reports_an_error(monkeypatch):
    from backend.app import main
    monkeypatch.setitem(main.JOB_TARGETS, "signallab", lambda req: {"x": float("nan")})
    c = TestClient(app)
    job_id = c.post("/api/jobs/signallab", json={"filename": "BTC_USDT_1h.csv", "strategy_code": "x"}).json()["job_id"]
    import time
    deadline = time.monotonic() + 60          # a deadline, not a count: a busy machine must not fail the test
    while True:
        job = c.get(f"/api/jobs/{job_id}").json()
        if job["status"] != "running" or time.monotonic() > deadline:
            break
        time.sleep(0.02)
    assert job["status"] == "error" and "not valid JSON" in job["error"]


def test_finished_jobs_do_not_pile_up_in_memory():
    from backend.app import main
    for k in range(main.MAX_FINISHED_JOBS + 5):
        main.JOBS[f"old{k}"] = {"job_id": f"old{k}", "status": "done", "started_at": 0.0, "finished_at": float(k), "result": {}}
    main.JOBS["live"] = {"job_id": "live", "status": "running", "started_at": 0.0}
    main._prune_jobs()
    assert "live" in main.JOBS and "old0" not in main.JOBS
    assert sum(j["status"] != "running" for j in main.JOBS.values()) == main.MAX_FINISHED_JOBS
    main.JOBS.clear()


def test_engine_version_covers_everything_that_changes_a_result():
    from backend.app.core.runs import VERSIONED_SOURCES
    import os
    names = {os.path.basename(p) for p in VERSIONED_SOURCES}
    assert {"strategy_engine.py", "fastpath.py", "strategy_runner.py", "operators.py", "metrics.py", "loader.py"} <= names


def test_a_stray_file_does_not_break_the_run_list():
    from backend.app.core import runs
    import os
    os.makedirs(runs.RUNS_DIR, exist_ok=True)
    for name, text in (("bad-name.json", "{}"), ("corrupt.json", "{not json")):
        with open(os.path.join(runs.RUNS_DIR, name), "w") as fh:
            fh.write(text)
    assert runs.list_runs() == []


def test_trade_prices_keep_the_precision_of_small_tick_contracts():
    close = 0.0067885 + np.arange(40) * 5e-7
    s = StrategySettings(**{**FIXED, "tick_size": 5e-7, "slippage_value": 0, "point_value": 12500000.0})
    sig = np.zeros(40)
    sig[5:15] = 1
    assert StrategyEngine(s).run(_bars(close), sig)["trades"][0]["entry_price"] == pytest.approx(close[6], abs=1e-9)
