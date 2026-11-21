"""Regression tests from the full correctness audit."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core.metrics import calculate_report, trade_stats
from backend.app.core.monte_carlo import synthetic_ohlcv
from backend.app.core.prop_firm import PropRules, simulate_account
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.data import loader


def bars(n=6):
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame({"dt": ts, "timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                         "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0})


def test_fractional_signals_are_rejected_instead_of_silently_rounded():
    with pytest.raises(ValueError, match="whole number"):
        StrategyEngine().run(bars(), np.array([0, 0.5, 1, 1, 0, 0]))
    StrategyEngine().run(bars(), np.array([0, 1.0, 1, np.nan, 0, 0]))  # NaN = flat (indicator warm-up)


def test_profit_factor_without_losses_is_undefined_not_99():
    t = {"pnl": 10.0, "pnl_pct": 1.0, "duration_bars": 1, "commission": 0.0, "mae_pct": 0.0, "mfe_pct": 0.0, "qty": 1.0}
    assert trade_stats([t], 1000)["profit_factor"] is None


def test_cagr_uses_elapsed_time():
    year = pd.date_range("2023-01-01", "2024-01-01", freq="D")  # 366 points spanning exactly 365 days
    eq = np.linspace(100.0, 200.0, len(year))
    r = calculate_report(eq, [], [], eq, (((year - pd.Timestamp(0)) // pd.Timedelta(seconds=1))).to_numpy(), 100.0, 0.0, 0.0)
    assert r["cagr_pct"] == pytest.approx((2.0 ** (365.25 / 365) - 1) * 100, abs=0.01)


def test_duplicate_timestamps_keep_the_last_row_in_file_order(tmp_path, monkeypatch):
    # Large and shuffled: a non-stable sort keeps an arbitrary duplicate here.
    rng = np.random.default_rng(0)
    minutes = rng.integers(0, 5000, 50_000)
    stamps = pd.to_datetime(minutes, unit="m").strftime("%Y-%m-%d %H:%M:%S")
    order = np.arange(50_000, dtype=float)  # close = row number in the file
    pd.DataFrame({"timestamp": stamps, "open": 1.0, "high": 1.0, "low": 1.0, "close": order, "volume": 1.0}) \
        .to_csv(tmp_path / "dup.csv", index=False)
    monkeypatch.setenv("BF_DATA_DIRS", str(tmp_path))
    fid = next(f["filename"] for f in loader.list_data_files() if f["filename"].endswith("dup.csv"))
    df = loader.load_dataset(fid)
    expected = pd.Series(order).groupby(stamps).max()  # the last occurrence has the highest row number
    assert (df.set_index("timestamp")["close"] == expected.reindex(df["timestamp"]).to_numpy()).all()


def test_futures_date_range_selects_whole_sessions(tmp_path, monkeypatch):
    # 1-minute ES bars Sun 18:00 -> Wed 17:00 ET (close-stamped, MultiCharts style)
    stamps = pd.date_range("2024-03-03 18:01", "2024-03-06 17:00", freq="min")
    halt = ((stamps.hour == 17) & (stamps.minute > 0)) | ((stamps.hour == 18) & (stamps.minute == 0))
    stamps = stamps[~halt]  # daily 17:00-18:00 halt: last stamp 17:00, next 18:01
    n = len(stamps)
    pd.DataFrame({"Date": stamps.strftime("%Y%m%d"), "Time": stamps.strftime("%H%M%S"), "Open": 1.0,
                  "High": np.arange(n) + 2.0, "Low": 1.0, "Close": 1.0, "Volume": 1}).to_csv(tmp_path / "ES_T.csv", index=False)
    monkeypatch.setenv("BF_DATA_DIRS", str(tmp_path))
    fid = next(f["filename"] for f in loader.list_data_files() if f["filename"].endswith("ES_T.csv"))
    daily = loader.load_dataset(fid, "1D", "2024-03-05", "2024-03-05")
    # Exactly the Tuesday session: Mon 18:00 -> Tue 17:00, all 23 hours of it
    assert len(daily) == 1 and daily["timestamp"].iloc[0] == "2024-03-05 00:00:00"
    assert daily["volume"].iloc[0] == 23 * 60
    prices, offsets = loader.intrabar_paths(fid, daily, "2024-03-05", "2024-03-05")
    assert offsets[1] - offsets[0] == 23 * 60 * 4  # magnifier sees the same session


def test_synthetic_bars_keep_all_non_price_columns():
    df = bars()
    syn = synthetic_ohlcv(df, df["close"].to_numpy() * 1.01, np.random.default_rng(0))
    assert "dt" in syn.columns and (syn["dt"] == df["dt"]).all()


def test_daily_loss_limit_cuts_the_trade_at_the_limit_intraday():
    rules = PropRules(start_balance=50_000, profit_target=3_000, max_drawdown=2_000, daily_loss_limit=1_000, max_days=5)
    # The trade dips 1,200 before closing at -100: the firm liquidates it at -1,000 and ends the day.
    out = simulate_account([[(-100.0, -1200.0), (500.0, 0.0)]], rules)
    assert out == {"result": "open", "days": 1, "balance": 49_000.0}


def test_engine_version_tracks_engine_source():
    import hashlib
    from backend.app.core import runs
    files = runs.VERSIONED_SOURCES
    from pathlib import Path
    digest = hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()[:12]
    assert runs.ENGINE_VERSION == digest and any(f.endswith("strategy_engine.py") for f in files)


def test_synthetic_paths_that_hit_the_price_floor_are_reported():
    from backend.app.core.monte_carlo import run_monte_carlo
    from backend.app.core.strategy_runner import compile_strategy
    from backend.app.core.templates import SMA_CROSS
    n = 600
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    close = 100 + 90 * np.sin(np.arange(n) / 3)  # huge moves relative to price: additive walks cross zero
    df = pd.DataFrame({"dt": ts, "timestamp": ts.astype(str), "unix_time": ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)),
                       "open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1.0})
    fn, _ = compile_strategy(SMA_CROSS)
    res = run_monte_carlo(df, fn, StrategySettings(), method="brownian", n_sims=20, seed=1)
    assert res["floored_paths"] > 0
