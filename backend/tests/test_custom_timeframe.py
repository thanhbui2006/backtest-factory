import numpy as np
import pandas as pd
import pytest

from backend.app.data.loader import resample


def test_custom_minutes_aggregate_ohlcv():
    dt = pd.date_range("2024-01-02 09:30", periods=9, freq="1min")
    df = pd.DataFrame({"dt": dt, "open": np.arange(9.0), "high": np.arange(9.0) + 1,
                       "low": np.arange(9.0) - 1, "close": np.arange(9.0) + 0.5, "volume": 1.0})
    out = resample(df, "3m")
    assert list(out["open"]) == [0, 3, 6] and list(out["close"]) == [2.5, 5.5, 8.5]
    assert list(out["high"]) == [3, 6, 9] and list(out["low"]) == [-1, 2, 5] and list(out["volume"]) == [3, 3, 3]


@pytest.mark.parametrize("bad", ["3x", "0m", "m", "15min", ""])
def test_rejects_bad_timeframe(bad):
    with pytest.raises(ValueError):
        resample(pd.DataFrame(), bad)
