"""Bad input must give HTTP 400 with a reason, never 500 (found in the 2026-11-21 audit)."""
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.optimizer import build_grid
from backend.app.core.stress import wfm_windows

c = TestClient(app, raise_server_exceptions=False)
RTH = "market/futures_1m_rth/ES_1m_RTH_2017-04-17_to_2026-05-18_NY.csv"


def _code(body):
    return "import numpy as np\nimport pandas as pd\n\ndef generate_signals(df: pd.DataFrame, fast_period=20) -> np.ndarray:\n    " + body + "\n"


def _has(f):
    return any(x["filename"] == f for x in c.get("/api/data/files").json()["files"])


def test_lab_inputs_bounded():
    assert c.post("/api/lab/tsmom", json={"filename": RTH, "capital": 0}).status_code == 422
    assert c.post("/api/lab/frontier", json={"filenames": [RTH, RTH], "years": -1}).status_code == 422


def test_wfm_and_grid_limits():
    with pytest.raises(ValueError):
        wfm_windows(1000, 0, 100.0)
    with pytest.raises(ValueError):
        build_grid({"fast_period": {"start": 1, "stop": 1e9, "step": 1}}, {"fast_period": 20})
    r = c.post("/api/optimize/wfm", json={"filename": RTH, "strategy_code": _code("return np.zeros(len(df))"),
                                          "ranges": {}, "wfm_runs": [0, 4, 6], "wfm_oos": [10, 20, 100]})
    assert r.status_code == 422


def test_strategy_runtime_errors_and_few_trades_are_400():
    base = {"filename": "BTC_USDT_1h.csv", "timeframe": "raw"}
    r = c.post("/api/optimize/robustness", json={**base, "strategy_code": _code('return df["nope"].to_numpy()')})
    assert r.status_code == 400 and "nope" in r.text
    for body in ("return np.zeros(len(df))", "s = np.zeros(len(df)); s[5:8] = 1.0; return s"):
        r = c.post("/api/analyze/trades_ml", json={**base, "strategy_code": _code(body)})
        assert r.status_code == 400, r.text
    assert c.post("/api/ml/run", json={"is_end": "garbage"}).status_code == 400


def test_engine_metrics_audit_fixes():
    import math
    import numpy as np
    import pandas as pd
    from backend.app.core.metrics import calculate_report, ras_sharpe
    from backend.app.core.monte_carlo import run_monte_carlo
    from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
    rng = np.random.default_rng(1)
    n = 2000
    c = 100 + np.cumsum(rng.normal(0, 1, n)); c = np.maximum(c, 5)
    ts = pd.date_range("2020-01-01", periods=n, freq="h")
    df = pd.DataFrame({"timestamp": ts.astype(str), "open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1.0})
    sig = np.where(np.arange(n) % 50 < 25, 1.0, 0.0)
    s = StrategySettings(initial_capital=10000, order_size_type="percent_of_equity", order_size=100, commission_value=0, slippage_value=0)
    no, yes = StrategyEngine(s).run(df.copy(), sig)["metrics"], StrategyEngine(s).run(df.assign(unix_time=ts.asi8 // 10 ** 9), sig)["metrics"]
    assert no["periods_per_year"] == yes["periods_per_year"] and no["sharpe_ratio"] == yes["sharpe_ratio"]   # F1
    r = calculate_report(equity=np.array([10100.0]), trades=[], open_trades=[], closes=np.array([100.0]),
                         unix_times=np.array([1600000000]), initial_capital=10000.0, commission_paid=0.0, max_qty_held=1.0)
    assert r["cagr_pct"] is None                                                                               # F2
    x = rng.normal(0.005, 0.01, (2000, 1))
    assert ras_sharpe(x, periods_per_year=252.0, sims=200)["best_sharpe_ann"] == pytest.approx(x.mean() / x.std() * math.sqrt(252), rel=1e-3)  # F4
    sg = np.zeros(n)
    for k in range(0, n, 50):
        sg[k:k + 30] = 2.0
    s2 = StrategySettings(initial_capital=10000, order_size_type="percent_of_equity", order_size=20, pyramiding=2, commission_value=0, slippage_value=0)
    d2 = df.assign(unix_time=ts.asi8 // 10 ** 9)
    real = StrategyEngine(s2).run(d2.copy(), sg.copy())["metrics"]["total_return_pct"]
    mc = run_monte_carlo(d2, lambda d: sg.copy(), s2, method="trade_shuffle", n_sims=20)
    assert mc["total_return_pct"]["p50"] == pytest.approx(real, abs=0.02) and "overlapping" in mc["resampled"]  # F3


def test_long_only_warns_about_dropped_short_signals():
    code = _code("s = np.zeros(len(df)); s[10:20] = -1.0; s[30:40] = 1.0; return s")
    r = c.post("/api/backtest/run", json={"filename": "BTC_USDT_1h.csv", "strategy_code": code, "direction": "long_only"})
    assert r.status_code == 200 and any("treated as flat" in w for w in r.json()["warnings"])


def test_trade_removal_ranks_by_dollars_when_not_compounding():
    from backend.app.core.stress import trade_removal
    t = [{"pnl": p, "return_on_equity_pct": r} for p, r in ((300, 1.5), (200, 4.0), (-100, -1), (50, .5), (80, .8))]
    out = trade_removal(t, compounding=False, capital=10000)
    assert out["top_trade_share_pct"] == pytest.approx(300 / 530 * 100, abs=0.01)
    assert next(r for r in out["rows"] if r["trades_removed"] == 1)["net_profit"] == 230
