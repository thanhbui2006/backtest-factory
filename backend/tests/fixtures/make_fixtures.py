"""Rebuild the synthetic test bars: python backend/tests/fixtures/make_fixtures.py
1500 hourly bars from 2024-01-01 (tests rely on that range, e.g. lockbox 2024-02-15). BTC seed 4 is chosen so the
1D bar-magnifier test sees stop and target in one day and SMA-cross break-even cost is positive. Economic_Events is a copy of the real file."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for name, seed, p0 in [("BTC_USDT_1h.csv", 4, 42000.0), ("ETH_USDT_1h.csv", 2, 2300.0)]:
    rng = np.random.default_rng(seed)
    n = 1500
    ret = rng.normal(0, 0.008, n) + 0.002 * np.sin(np.arange(n) / 60)  # noise plus slow swings so MA crosses trade
    close = p0 * np.exp(np.cumsum(ret))
    open_ = np.r_[p0, close[:-1]]
    wick = np.abs(rng.normal(0, 0.003, (2, n))) * close
    pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
                  "open": open_.round(2), "high": (np.maximum(open_, close) + wick[0]).round(2),
                  "low": (np.minimum(open_, close) - wick[1]).round(2), "close": close.round(2),
                  "volume": rng.integers(10, 1000, n)}).to_csv(os.path.join(HERE, name), index=False)
