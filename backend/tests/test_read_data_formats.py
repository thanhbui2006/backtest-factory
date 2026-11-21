import pandas as pd

from backend.app.data import loader
from backend.app.data.instruments import detect_instrument


def test_crypto_pairs_are_not_cme_futures():
    for name in ("BTC_USDC-1m.feather", "BTC_USDC_USDC-1m-futures.feather", "ETH_USDE_USDE-1m-futures.feather"):
        assert detect_instrument(name) is None
    assert detect_instrument("BTC_1m_Continuous_BackAdj_2017-2026_MultiCharts.csv")["symbol"] == "BTC"


def test_only_backtestable_bar_files_are_listed():
    keep = ["x/BTC_USDC-1m.feather", "x/SOL_USDC_USDC-1m-futures.feather", "x/NQ_1m.parquet", "x/VIX_Daily.csv"]
    drop = ["x/BTC_USDC-15m.feather", "x/BTC_USDC-1Mo.feather", "x/BTC_USDC_USDC-3m-futures.feather",
            "x/BTC_USDC_USDC-1h-funding_rate.feather", "x/BTC_USDC_USDC-1h-mark.feather",
            "x/Economic_Events_RedImpact_1990+.csv"]
    assert all(loader._is_bar_file(p) for p in keep)
    assert not any(loader._is_bar_file(p) for p in drop)


def test_feather_crypto_keeps_utc_across_dst(tmp_path):
    ts = pd.date_range("2025-11-02 04:00", periods=180, freq="1min", tz="UTC")  # spans NY 01:00 twice
    df = pd.DataFrame({"date": ts, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1.0})
    path = tmp_path / "BTC_USDC-1m.feather"
    df.to_feather(path)
    out = loader._parse(str(path))
    assert len(out) == 180 and out.attrs["quality"]["duplicate_timestamps_dropped"] == 0
    assert out["dt"].iloc[0] == pd.Timestamp("2025-11-02 04:00")


def test_parquet_with_datetime_index(tmp_path):
    idx = pd.DatetimeIndex(pd.date_range("2024-01-02 15:00", periods=3, freq="1min", tz="UTC"), name="ts_event")
    df = pd.DataFrame({"open": [1.0, 2, 3], "high": [2.0, 3, 4], "low": [0.5, 1, 2], "close": [1.5, 2.5, 3.5],
                       "volume": 1.0}, index=idx)
    path = tmp_path / "ES_1m_full.parquet"
    df.to_parquet(path)
    out = loader._parse(str(path))
    assert list(out["dt"]) == list(pd.date_range("2024-01-02 10:00", periods=3, freq="1min"))  # NY wall time
