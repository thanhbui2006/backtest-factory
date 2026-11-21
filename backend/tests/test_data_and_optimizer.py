
import numpy as np
import pandas as pd
import pytest

from backend.app.core.optimizer import RobustnessCriteria, WalkForwardConfig, build_grid, make_windows, optimize, walk_forward
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.strategy_runner import compile_strategy
from backend.app.core.templates import TEMPLATES
from backend.app.data import loader
from backend.app.data.instruments import detect_instrument, get_instrument


@pytest.fixture
def mc_root(tmp_path, monkeypatch):
    """A temporary extra data root holding a MultiCharts-style 1-minute export."""
    root = tmp_path / "ext"
    root.mkdir()
    rng = np.random.default_rng(0)
    n = 3 * 24 * 60
    stamps = pd.date_range("2024-03-04 00:01", periods=n, freq="min")  # close-stamped like MultiCharts
    close = 18000 + np.cumsum(rng.normal(0, 2, n))
    pd.DataFrame({
        "Date": stamps.strftime("%Y%m%d"), "Time": stamps.strftime("%H%M%S"),
        "Open": close - 0.25, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 10,
    }).to_csv(root / "NQ_CONTINUOUS_TEST_1M.csv", index=False)
    monkeypatch.setenv("BF_DATA_DIRS", str(root))
    return root


def test_multicharts_csv_is_shifted_to_bar_open_and_resampled(mc_root):
    files = {f["filename"]: f for f in loader.list_data_files()}
    fid = next(k for k in files if k.endswith("NQ_CONTINUOUS_TEST_1M.csv"))
    assert files[fid]["instrument"] == "NQ"
    raw = loader.load_dataset(fid)
    assert raw["timestamp"].iloc[0] == "2024-03-04 00:00:00"
    hourly = loader.load_dataset(fid, "1h")
    assert len(hourly) == 72
    assert hourly["volume"].iloc[0] == 600  # 60 one-minute bars x 10
    day = loader.load_dataset(fid, "15m", "2024-03-05", "2024-03-05")
    # NQ trade date 2024-03-05 = the session from Mon 18:00 to Tue 17:59 ET
    assert day["timestamp"].iloc[0] == "2024-03-04 18:00:00" and day["timestamp"].iloc[-1] == "2024-03-05 17:45:00"


def test_dataset_ids_cannot_escape_data_roots(mc_root):
    with pytest.raises(FileNotFoundError):
        loader.load_dataset("../../../../etc/passwd")
    with pytest.raises(FileNotFoundError):
        loader.load_dataset("backend/app/main.py")


def test_instrument_detection():
    assert detect_instrument("ES_CONTINUOUS_BACKADJUSTED_1M.csv")["point_value"] == 50
    assert detect_instrument("QQQ 1m Data.parquet")["symbol"] == "QQQ"
    assert detect_instrument("BTC_USDT_1h.csv") is None  # crypto spot, not CME futures
    assert get_instrument("nq")["min_avg_trade"] == 70


def test_point_value_scales_pnl_and_threshold_flag():
    ts = pd.date_range("2024-01-01", periods=6, freq="h")
    df = pd.DataFrame({"timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                       "open": [100, 100, 100, 104, 104, 104.0], "high": 104.0, "low": 100.0,
                       "close": [100, 100, 100, 104, 104, 104.0], "volume": 1.0})
    s = StrategySettings(order_size_type="fixed", order_size=2, point_value=20.0, commission_type="cash_per_contract",
                         commission_value=5.0, slippage_value=0.0, min_avg_trade=70.0)
    res = StrategyEngine(s).run(df, np.array([0, 1, 1, 1, 0, 0.0]))
    (t,) = [t for t in res["trades"] if not t["open"]]
    assert t["pnl"] == pytest.approx(2 * 4 * 20 - 2 * 2 * 5)  # 160 gross - 20 commission
    m = res["metrics"]
    assert m["avg_trade_per_contract"] == pytest.approx(70.0)
    assert m["avg_trade_threshold_pass"] is True


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t["id"])
def test_templates_have_no_lookahead(template):
    """Changing future prices must not change any earlier signal."""
    df = loader.load_dataset("BTC_USDT_1h.csv")
    fn, error = compile_strategy(template["code"])
    assert error is None and fn.parameters
    base = fn(df.copy())
    cut = 900
    future = df.copy()
    future.loc[cut:, ["open", "high", "low", "close"]] *= np.linspace(0.5, 2.0, len(df) - cut)[:, None]
    np.testing.assert_array_equal(base[:cut], fn(future)[:cut])


def test_build_grid_keeps_integer_parameters():
    grid = build_grid({"fast_period": {"start": 10, "stop": 30, "step": 10}}, {"fast_period": 20, "slow_period": 50})
    assert [g["fast_period"] for g in grid] == [10, 20, 30]
    assert all(isinstance(g["fast_period"], int) and g["slow_period"] == 50 for g in grid)
    with pytest.raises(ValueError):
        build_grid({"nope": {"start": 1, "stop": 2, "step": 1}}, {"fast_period": 20})


def test_rolling_and_anchored_windows():
    times = pd.Series(pd.date_range("2020-01-01", "2022-12-31", freq="D"))
    rolling = make_windows(times, WalkForwardConfig(is_days=365, oos_days=91))
    anchored = make_windows(times, WalkForwardConfig(is_days=365, oos_days=91, anchored=True))
    assert len(rolling) == len(anchored) == 8
    assert rolling[1]["is"][0] > rolling[0]["is"][0] and anchored[1]["is"][0] == 0
    for w in rolling:
        assert w["is"][1] == w["oos"][0]  # OOS starts exactly where IS ends: no overlap, no gap


def test_optimize_and_walk_forward_end_to_end():
    from backend.app.core.templates import SMA_CROSS
    ds = ("BTC_USDT_1h.csv", "raw", None, None)
    ranges = {"fast_period": {"start": 10, "stop": 20, "step": 10}, "slow_period": {"start": 40, "stop": 60, "step": 20}}
    grid = optimize(ds, SMA_CROSS, StrategySettings(), ranges, min_trades=1, workers=2)
    assert grid["combinations"] == 4 and grid["best"] is not None

    cfg = WalkForwardConfig(is_days=20, oos_days=7, min_is_trades=1,
                            criteria=RobustnessCriteria(min_trades_per_oos_run=None))
    wf = walk_forward(ds, SMA_CROSS, StrategySettings(), ranges, cfg, workers=2)
    assert wf["completed_runs"] >= 4
    assert {c["name"] for c in wf["checks"]} >= {"Walk-forward efficiency % ≥", "Avg OOS profit factor (each capped at 10) ≥"}
    assert isinstance(wf["passed"], bool) and wf["oos_equity"]


OLD_LEAKY_SMA = '''
import numpy as np
def generate_signals(df, fast_period=20, slow_period=50):
    c = df["close"].to_numpy()
    fast = np.convolve(c, np.ones(fast_period) / fast_period, mode="same")   # centered window: reads the future
    slow = np.convolve(c, np.ones(slow_period) / slow_period, mode="same")
    return (fast > slow).astype(float)
'''


def test_lookahead_detector_flags_the_old_template_and_passes_causal_ones():
    from backend.app.core.strategy_runner import detect_lookahead
    from backend.app.core.templates import SMA_CROSS
    df = loader.load_dataset("BTC_USDT_1h.csv")
    leaky, _ = compile_strategy(OLD_LEAKY_SMA)
    assert "LOOKAHEAD" in detect_lookahead(leaky, df, leaky(df))
    causal, _ = compile_strategy(SMA_CROSS)
    assert detect_lookahead(causal, df, causal(df)) is None


def test_quality_report_and_futures_session_days(mc_root):
    fid = next(f["filename"] for f in loader.list_data_files() if f["filename"].endswith("NQ_CONTINUOUS_TEST_1M.csv"))
    daily = loader.load_dataset(fid, "1D")
    # Buckets start at the 18:00 ET Globex open and are labelled by trade date (next day 00:00)
    assert set(daily["bar_start"].dt.strftime("%H:%M")) == {"18:00"}
    assert set(daily["timestamp"].str[11:16]) == {"00:00"}
    assert (daily["dt"] - daily["bar_start"] == pd.Timedelta(hours=6)).all()
    q = daily.attrs["quality"]
    assert q["session_offset"] == "18h" and q["invalid_ohlc_bars"] == 0 and q["warnings"] == []


def test_sharpe_annualization_uses_observed_bars_per_year():
    from backend.app.core.metrics import infer_periods_per_year
    # 6.5h RTH sessions, 26 x 15m bars per day, 252 days -> ~6552 bars/year, not 35,064
    days = pd.bdate_range("2024-01-01", periods=252)
    stamps = np.concatenate([(d + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(np.arange(26) * 15, "m") - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
                             for d in days])
    ppy = infer_periods_per_year(stamps)
    assert 6300 < ppy < 7100  # ~26 bars x ~260 sessions; the old spacing-based estimate gave 35,064


def test_bar_magnifier_uses_real_intrabar_order(mc_root):
    """Hour 2: open 100, high 106, low 96. The OHLC heuristic (open nearer the low) walks the low first and
    stops out at 97; the minute bars actually rally through the 105 target first."""
    up = np.linspace(100, 106, 20)
    down = np.linspace(106, 96, 20)
    hour2 = np.concatenate((up, down, np.full(20, 101.0)))
    close = np.concatenate((np.full(60, 100.0), hour2))
    stamps = pd.date_range("2024-03-04 10:01", periods=len(close), freq="min")  # close-stamped
    opens = np.concatenate(([100.0], close[:-1]))
    pd.DataFrame({"Date": stamps.strftime("%Y%m%d"), "Time": stamps.strftime("%H%M%S"), "Open": opens,
                  "High": np.maximum(opens, close), "Low": np.minimum(opens, close), "Close": close,
                  "Volume": 1}).to_csv(mc_root / "ES_MAG_TEST.csv", index=False)
    fid = next(f["filename"] for f in loader.list_data_files() if f["filename"].endswith("ES_MAG_TEST.csv"))
    bars = loader.load_dataset(fid, "1h")
    assert len(bars) == 2 and bars["high"].iloc[1] == 106 and bars["low"].iloc[1] == 96

    s = dict(stop_loss_pct=3, take_profit_pct=5, commission_value=0.0, slippage_value=0.0)
    signals = np.array([1.0, 1.0])  # long from hour 2's open
    (plain,) = [t for t in StrategyEngine(StrategySettings(**s)).run(bars, signals)["trades"] if not t["open"]]
    (mag,) = [t for t in StrategyEngine(StrategySettings(bar_magnifier=True, **s)).run(
        bars, signals, loader.intrabar_paths(fid, bars))["trades"] if not t["open"]]
    assert (plain["exit_reason"], plain["exit_price"]) == ("SL", 97.0)
    assert (mag["exit_reason"], mag["exit_price"]) == ("TP", 105.0)


FILLS_EXTRA_ON_PREFIX = '''
import numpy as np
def generate_signals(df):
    n = len(df)
    c = df["close"].to_numpy()
    fill(0, 1, c[0], "in")
    fill(n - 1, 0, c[n - 1], "out")   # "last bar" depends on how much data exists: future-dependent
    s = np.ones(n)
    s[-1] = 0
    return s
'''


def test_lookahead_detector_reports_extra_fills_on_truncated_data_instead_of_crashing():
    from backend.app.core.strategy_runner import detect_lookahead
    df = loader.load_dataset("BTC_USDT_1h.csv")
    fn, _ = compile_strategy(FILLS_EXTRA_ON_PREFIX)
    msg = detect_lookahead(fn, df, fn(df))
    assert msg and "LOOKAHEAD" in msg and f"bar {int(len(df) * 0.5) - 1}" in msg


def test_robust_sharpe_scores_grid_neighbours():
    from backend.app.core.optimizer import robust_sharpe_scores
    combos = [{"a": a, "b": b} for a in (1, 2, 3) for b in (10, 20)]
    sh = [0.1, 0.2, 1.5, 0.3, 0.4, 0.5]            # (1,10) (1,20) (2,10) (2,20) (3,10) (3,20)
    sh2 = [0.0, 0.1, 1.4, 0.2, 0.3, 0.4]
    out = robust_sharpe_scores(combos, ["a", "b"], sh, sh2)
    # (2,10): neighbours (1,10)=.1, (3,10)=.4, (2,20)=.3 -> median(1.5,.1,.4,.3) = .35 < 1.4 at 2x costs
    assert out[2]["neighbours"] == 3 and out[2]["robust_sharpe"] == pytest.approx(0.35)
    assert out[0]["robust_sharpe"] == pytest.approx(0.0)            # cost-limited: min(0.0, median(.1,.2,1.5))
    assert robust_sharpe_scores(combos, ["a", "b"], [None] + sh[1:], sh2)[0]["robust_sharpe"] is None


def test_optimize_ranks_by_robust_sharpe_and_walk_forward_refuses_it():
    from backend.app.core.templates import SMA_CROSS
    ds = ("BTC_USDT_1h.csv", "raw", None, None)
    ranges = {"fast_period": {"start": 10, "stop": 20, "step": 5}, "slow_period": {"start": 40, "stop": 60, "step": 10}}
    st = StrategySettings(commission_type="cash_per_order", commission_value=5.0, slippage_type="ticks", slippage_value=2)
    g = optimize(ds, SMA_CROSS, st, ranges, fitness="robust_sharpe", min_trades=1, workers=2)
    q = [r for r in g["results"] if r["qualified"]]
    vals = [r["metrics"]["robust_sharpe"] for r in q]
    assert all(v is not None for v in vals) and vals == sorted(vals, reverse=True)
    for r in q:
        m = r["metrics"]
        assert m["robust_sharpe"] == pytest.approx(min(m["sharpe_2x_costs"], m["neighbour_median_sharpe"]))
        assert m["sharpe_2x_costs"] <= m["sharpe_ratio"] + 1e-9                 # doubling costs cannot help
    with pytest.raises(ValueError):
        walk_forward(ds, SMA_CROSS, StrategySettings(), ranges, WalkForwardConfig(fitness="robust_sharpe"))
