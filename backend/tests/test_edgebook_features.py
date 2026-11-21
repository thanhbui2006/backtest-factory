"""IS/OOS split report, Monte Carlo drawdown histogram, stop/target grid."""
import numpy as np
import pytest
from starlette.testclient import TestClient

from backend.app.core.optimizer import stop_target_grid
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.core.templates import SMA_CROSS
from backend.app.data.loader import load_dataset
from backend.app.main import app

DS = ("BTC_USDT_1h.csv", "raw", None, None)


@pytest.fixture
def client():
    return TestClient(app)


def test_oos_split_segments_partition_the_run(client):
    body = {"filename": "BTC_USDT_1h.csv", "strategy_code": SMA_CROSS, "oos_pct": 30, "direction": "long_short"}
    d = client.post("/api/backtest/run", json=body).json()
    o = d["oos"]
    assert o["is"]["bars"] + o["oos"]["bars"] == d["total_bars"] == 1500
    assert o["oos"]["bars"] == 450
    # segment equity changes add up to the whole run's net profit
    assert abs(o["is"]["net_profit"] + o["oos"]["net_profit"] - d["metrics"]["net_profit"]) < 0.02
    closed = [t for t in d["trades"] if not t["open"]]
    assert o["is"]["total_trades"] + o["oos"]["total_trades"] == len(closed)
    assert all(t["entry_unix"] >= o["split_time"] for t in closed[-o["oos"]["total_trades"]:] if o["oos"]["total_trades"])
    assert "oos" not in client.post("/api/backtest/run", json={**body, "oos_pct": 0}).json()


@pytest.mark.parametrize("method", ["trade_shuffle", "gbm"])
def test_monte_carlo_drawdown_histogram_counts_every_simulation(client, method):
    body = {"filename": "BTC_USDT_1h.csv", "strategy_code": SMA_CROSS, "method": method, "n_sims": 40,
            "direction": "long_short"}
    d = client.post("/api/backtest/montecarlo", json=body).json()
    h = d["dd_hist"]
    assert sum(h["counts"]) == d["n_sims"] - d.get("failed_sims", 0)
    assert len(h["edges"]) == len(h["counts"]) + 1
    assert 0 <= h["pct_worse_than_real"] <= 100


def test_stop_target_cells_equal_direct_engine_runs():
    settings = StrategySettings(direction="long_short", stop_basis="points", point_value=1.0)
    res = stop_target_grid(DS, SMA_CROSS, settings, stops=[0, 500, 1500], targets=[0, 1000], holdout_pct=30, workers=2)
    assert len(res["cells"]) == 6 and res["in_sample_bars"] == 1050
    fn, _ = compile_strategy(SMA_CROSS)
    df = load_dataset(*DS)
    window = df.iloc[:1050].reset_index(drop=True)
    sig = fn(df.copy())[:1050]
    for cell in res["cells"]:
        s = StrategySettings(**{**settings.to_dict(), "stop_loss_pct": cell["stop"], "take_profit_pct": cell["target"]})
        m = StrategyEngine(s).run(window, sig)["metrics"]
        assert cell["metrics"]["net_profit"] == m["net_profit"]
        assert cell["metrics"]["total_trades"] == m["total_trades"]
        assert cell["holdout"] is not None
    # stops actually change the result
    assert len({c["metrics"]["net_profit"] for c in res["cells"]}) > 1


def test_stop_target_sweep_replaces_exits_in_code_and_refuses_fill():
    with_exits = SMA_CROSS.replace("    close = df[\"close\"]", "    exits(stop=7, target=9)\n    close = df[\"close\"]")
    assert "exits(stop=7" in with_exits
    s = StrategySettings(direction="long_short", stop_basis="points")
    a = stop_target_grid(DS, with_exits, s, stops=[0, 500], targets=[0, 1000], holdout_pct=30, workers=1)
    b = stop_target_grid(DS, SMA_CROSS, s, stops=[0, 500], targets=[0, 1000], holdout_pct=30, workers=1)
    assert [c["metrics"] for c in a["cells"]] == [c["metrics"] for c in b["cells"]]  # code exits() fully replaced
    code = "import numpy as np\ndef generate_signals(df):\n    fill(0, 1, df.close.iloc[0])\n    return np.ones(len(df))\n"
    with pytest.raises(ValueError, match="fill"):
        stop_target_grid(DS, code, StrategySettings(), [1], [1], workers=1)


def test_equity_thinning_keeps_every_extreme_and_only_real_bars():
    from backend.app.main import extremes_index
    rng = np.random.default_rng(5)
    eq = 1e5 + np.cumsum(rng.normal(0, 50, 471_610))
    peaks = np.maximum.accumulate(eq)
    dd = (eq - peaks) / peaks * 100
    idx = extremes_index(eq, dd)
    assert len(idx) <= 3000 * 5 and np.all(np.diff(idx) > 0) and idx[0] == 0 and idx[-1] == len(eq) - 1
    assert eq.argmax() in idx and eq.argmin() in idx and dd.argmin() in idx
    # every bucket's own extremes survive, not only the global ones
    edges = np.linspace(0, len(eq), 3001).astype(int)
    for lo, hi in zip(edges[:-1:97], edges[1::97]):
        assert lo + eq[lo:hi].argmin() in idx and lo + dd[lo:hi].argmin() in idx
    small = np.arange(100.0)
    assert np.array_equal(extremes_index(small, small * 0), np.arange(100))
