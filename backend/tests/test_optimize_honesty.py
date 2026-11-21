"""Grid optimization must not present statistically empty results as the best ones."""

from backend.app.core.optimizer import optimize
from backend.app.core.strategy_engine import StrategySettings
from backend.app.core.templates import VOL_ZSCORE, SMA_CROSS

DS = ("BTC_USDT_1h.csv", "raw", None, None)


def test_rows_below_min_trades_never_rank_above_qualified_rows():
    ranges = {"mean_length": {"start": 16, "stop": 48, "step": 16}, "entry_z": {"start": 0.5, "stop": 1.5, "step": 0.5}}
    res = optimize(DS, VOL_ZSCORE, StrategySettings(), ranges, min_trades=10, workers=2)
    flags = [r["qualified"] for r in res["results"]]
    assert flags == sorted(flags, reverse=True)  # all qualified rows first
    assert res["best"] is None or res["best"]["qualified"]


def test_grid_reports_a_holdout_the_optimizer_never_saw():
    ranges = {"fast_period": {"start": 10, "stop": 30, "step": 10}}
    res = optimize(DS, SMA_CROSS, StrategySettings(), ranges, min_trades=1, holdout_pct=30, workers=2)
    row = res["results"][0]
    assert {"metrics", "holdout"} <= set(row)
    assert res["holdout_start"] > res["in_sample_start"]
    # In-sample + holdout bars partition the data
    assert res["in_sample_bars"] + res["holdout_bars"] == 1500


def test_random_sample_is_a_subset_and_reproducible():
    from backend.app.core.optimizer import optimize
    from backend.app.core.strategy_engine import StrategySettings
    from backend.app.data.loader import list_data_files
    f = list_data_files()[0]["filename"]
    code = "def generate_signals(df, a=5, b=20):\n    c = df['close']\n    return np.where(c.rolling(a).mean() > c.rolling(b).mean(), 1.0, 0.0)"
    rng = {"a": {"start": 2, "stop": 10, "step": 1}, "b": {"start": 20, "stop": 40, "step": 5}}
    full = optimize((f, "raw", None, None), code, StrategySettings(), rng, min_trades=0, workers=1)
    r1 = optimize((f, "raw", None, None), code, StrategySettings(), rng, min_trades=0, workers=1, max_evals=10)
    r2 = optimize((f, "raw", None, None), code, StrategySettings(), rng, min_trades=0, workers=1, max_evals=10)
    assert r1["combinations"] == 10 and r1["grid_size"] == full["combinations"] == 45
    assert [r["params"] for r in r1["results"]] == [r["params"] for r in r2["results"]]
    by_params = {tuple(sorted(r["params"].items())): r for r in full["results"]}
    for r in r1["results"]:  # identical numbers to the full grid, including the holdout
        g = by_params[tuple(sorted(r["params"].items()))]
        assert r["metrics"] == g["metrics"] and r["holdout"] == g["holdout"]
