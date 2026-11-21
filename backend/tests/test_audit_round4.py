"""Audit round 4: reproduced bugs, each test failed before its fix."""
import math
import time

import numpy as np
import pytest

from backend.app.core import cpcv as cpcv_mod
from backend.app.core import trials
from backend.app.core.monte_carlo import model_fit
from backend.app.core.multitest import ledoit_wolf
from backend.app.core.stress import _closed_equity_stats, best_of_n, eval_metric


def test_closed_equity_drawdown_never_exceeds_100():
    assert _closed_equity_stats([{"pnl": -150.0}], 100.0)["max_drawdown_pct"] == 100.0
    assert _closed_equity_stats([{"pnl": -80.0}, {"pnl": -80.0}], 100.0)["max_drawdown_pct"] == 100.0
    assert _closed_equity_stats([{"pnl": -50.0}], 100.0)["max_drawdown_pct"] == 50.0  # unchanged below ruin


def test_cpcv_rejects_split_with_empty_training_set():
    pnl = np.zeros((6, 3))
    pnl[:, 2] = 5.0
    with pytest.raises(ValueError):
        cpcv_mod.cpcv(pnl, n_groups=3, k_test=2, purge=1, embargo=1)


def test_eval_metric_large_power_does_not_hang():
    t = time.time()
    assert eval_metric("2**2**40", {}) == -math.inf
    assert time.time() - t < 10   # a hang guard, not a speed test: generous for a busy machine
    assert eval_metric("2**3", {}) == 8.0


def test_ledoit_wolf_block_longer_than_sample_is_an_error():
    rng = np.random.default_rng(0)
    r1, r2 = rng.normal(0.001, 0.01, 120), rng.normal(0.0, 0.01, 120)
    with pytest.raises(ValueError):
        ledoit_wolf(r1, r2, reps=50, block=121)
    assert ledoit_wolf(r1, r2, reps=50, block=10)["block"] == 10


def test_best_of_n_with_no_random_runs():
    assert best_of_n({"nets": [], "actual_net": 5.0, "random_median": 0.0}, 3) is None


def test_model_fit_constant_prices_does_not_fail_tail():
    assert "tail size" not in model_fit("brownian", np.full(50, 100.0), 0)["failed"]


def test_trial_count_survives_lockbox_end_date(monkeypatch):
    from backend.app.core import robustness
    code = "def generate_signals(df, fast=10):\n    return df\n"
    full = ("f.csv", "15m", "2020-01-01", "2024-12-31")
    key = trials.strategy_key(code, full)
    monkeypatch.setattr(trials, "_load", lambda: {key: {"total": 500, "effective": 40.0}})
    research = ("f.csv", "15m", "2020-01-01", "2024-06-30")
    assert robustness.trial_count(code, full, research) == 40


def test_nan_vix_is_unknown_not_high():
    from backend.app.core.metrics import _vix_regime
    assert _vix_regime(float("nan")) == "unknown"
    assert _vix_regime(31.0) == "VIX > 25"


def test_nan_benchmark_close_does_not_kill_analytics():
    import pandas as pd
    from backend.app.core.analytics import tear_sheet
    days = [int(d.strftime("%Y%m%d")) for d in pd.bdate_range("2024-01-01", periods=300)]
    close = np.linspace(100, 110, 300)
    close[100] = np.nan
    out = tear_sheet(days, 100000 + np.arange(300.0), close, [], 100000)
    assert "error" not in out


def test_submission_checks_positive_total_without_positive_year():
    from backend.app.core.metrics import submission_checks
    import inspect
    m = {"net_profit": 0.01, "sharpe_ratio": 0.5, "fitness": 0.1, "total_trades": 40, "profit_factor": 1.2,
         "max_drawdown_pct": 5.0, "avg_trade_threshold_pass": None, "lookahead": None}
    submission_checks(m, [{"year": 2023, "net_profit": 0.0}, {"year": 2024, "net_profit": 0.0}], [])


def test_report_partial_payloads_do_not_crash():
    from backend.app.core.report_pdf import build_report
    for p in ({"analytics": {"wealth": [1.0, 1.02], "dates": ["2024-01-02", "2024-01-03"],
                             "drawdown": [0.0, 0.0]}},
              {"metrics": {"total_trades": None}},
              {"analytics": {"crises": [{"name": "X", "strategy": None, "benchmark": 0.1, "strategy_dd": 0}]}},
              {"analytics": {"annual": {"years": [2024], "strategy": [0.1]}}}):
        assert build_report(p)[:5] == b"%PDF-"


def test_api_validation_and_strategy_errors():
    from fastapi.testclient import TestClient
    from backend.app.main import app, PropFirmRequest, PortfolioRequest
    import pydantic
    with pytest.raises(pydantic.ValidationError):
        PropFirmRequest(filename="x.csv", strategy_code="", contracts=[-1.0])
    a = {"name": "a", "initial_capital": 1000, "days": [20240102, 20240103], "equity": [1000, 1005]}
    with pytest.raises(pydantic.ValidationError):
        PortfolioRequest(assets=[a, {**a, "equity": [float("nan"), 1005]}], capital=1000)
    with pytest.raises(pydantic.ValidationError):
        PortfolioRequest(assets=[a, {**a, "days": [], "equity": []}], capital=1000)
    from backend.app.main import _Guarded
    def bad(df):
        return 1 / 0
    with pytest.raises(ValueError, match="ZeroDivisionError"):
        _Guarded(bad)(None)


def _crash_df(n=80):
    import pandas as pd
    ts = pd.date_range("2024-01-02 09:30", periods=n, freq="min")
    c = np.full(n, 100.0)
    c[40:] = 80.0
    o, h, l = c.copy(), c + 0.5, c - 0.5
    o[40], h[40], l[40] = 100.0, 100.5, 79.5
    return pd.DataFrame({"timestamp": ts, "open": o, "high": h, "low": l, "close": c, "volume": 500.0,
                         "unix_time": ts.astype("int64") // 10**9, "trade_day": 20240102})


@pytest.mark.parametrize("fast", [True, False])
def test_atr_stop_set_once_atr_warms_up(fast):
    from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
    from backend.app.core.strategy_runner import Signals
    s = np.ones(80).view(Signals)
    s.exits = {"basis": "atr", "long_stop": 2.0, "long_target": None, "short_stop": None, "short_target": None}
    s.fills = None
    st = StrategySettings(order_size_type="fixed", order_size=1, slippage_type="ticks", slippage_value=0, tick_size=0.25,
                          commission_type="cash_per_order", commission_value=0, point_value=1.0, atr_period=14)
    eng = StrategyEngine(st)
    eng.use_fast_path = fast
    t = eng.run(_crash_df(), s)["trades"][0]
    assert t["exit_reason"] == "SL" and t["exit_price"] == 98.0


def test_percent_slippage_fills_on_tick_grid():
    from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
    st = StrategySettings(slippage_type="percent", slippage_value=0.02, tick_size=0.25)
    x = StrategyEngine(st)._slip(4500.0)
    assert abs(x / 0.25 - round(x / 0.25)) < 1e-9 and x >= 0.9


def test_verdict_never_strong_with_a_failed_check():
    from backend.app.core.verdict import verdict, verdict_inputs
    x = verdict_inputs({"checks": [{"id": "sharpe", "label": "Sharpe ratio", "status": "FAIL"}]})
    v = verdict(x)
    assert v["level"] != "strong" and any(f["id"] == "checks_failed" for f in v["all"])


def test_fall_back_hour_maps_to_two_utc_hours():
    import pandas as pd
    wall = pd.Series(pd.to_datetime(["2026-11-01 01:30", "2026-11-01 01:30"]))
    first = ~wall.duplicated(keep="first").to_numpy()
    utc = wall.dt.tz_localize("America/New_York", ambiguous=first).dt.tz_convert("UTC")
    assert [str(t.time()) for t in utc] == ["05:30:00", "06:30:00"]


def test_impact_slippage_not_free_in_first_sessions():
    import pandas as pd
    from backend.app.core.strategy_engine import add_liquidity_columns as _with_liquidity
    days = np.repeat(np.arange(20240102, 20240112), 10)
    df = pd.DataFrame({"volume": 100.0, "close": 100 + np.random.default_rng(0).normal(0, 1, len(days)).cumsum(),
                       "trade_day": days})
    out = _with_liquidity(df)
    first = out["trade_day"] == 20240102
    assert out["liq_adv"][~first].notna().all()                       # from the second session on
    assert out["liq_sigma"][out["trade_day"] >= 20240105].notna().all()  # two past daily changes needed
    changed = df.copy()
    changed.loc[50:, "volume"] = 1e6                                  # causal: the future cannot change the past
    assert _with_liquidity(changed)["liq_adv"][:50].equals(out["liq_adv"][:50])


def test_sortino_and_calmar_undefined_not_zero_without_losses():
    from backend.app.core.metrics import calculate_report
    eq = 100 * 1.001 ** np.arange(1, 301)
    t = 1.7e9 + 86400 * np.arange(300)
    r = calculate_report(eq, [], [], eq, t, 100.0, 0.0, 0.0)
    assert r["sortino_ratio"] is None and r["calmar_ratio"] is None
