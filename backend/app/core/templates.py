"""Strategy templates.

plot(name, series, pane="price"|"lower") draws any series on the result chart, so you can check
the indicator is computed the way you meant. exits(stop, target, short_stop, short_target) sets
SL/TP in price points per entry; the engine fills them at the level inside the bar.
fill(bar, position, price, reason) makes execution explicit: the engine then executes only those fills,
at that bar and price (validated against the bar's high/low), e.g. entry on close or next open, exits at levels.
BRAIN-style time-series operators (ts_mean, ts_zscore, ts_rank, trade_when, ...) are available without import;
see backend/app/core/operators.py.
Convention: tunable parameters are keyword arguments of generate_signals with defaults;
the optimizer and walk-forward read them from the signature. Every indicator here is causal
(uses only bars <= t), so a signal at bar t can be filled on bar t+1 without lookahead.
"""

SMA_CROSS = '''# SMA Crossover — long while the fast SMA is above the slow SMA
import numpy as np
import pandas as pd

def generate_signals(df: pd.DataFrame, fast_period=20, slow_period=50) -> np.ndarray:
    """Return one value per bar: 1 = long, -1 = short, 0 = flat (n = n entries with pyramiding)."""
    close = df["close"]
    fast = close.rolling(int(fast_period)).mean()
    slow = close.rolling(int(slow_period)).mean()
    plot(f"SMA {fast_period}", fast)
    plot(f"SMA {slow_period}", slow)
    return np.where(fast > slow, 1.0, 0.0)
'''

RSI_REVERSION = '''# RSI Mean Reversion — enter when oversold, hold until overbought
import numpy as np
import pandas as pd

def generate_signals(df: pd.DataFrame, period=14, oversold=35, overbought=65) -> np.ndarray:
    close = df["close"]
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()   # Wilder smoothing
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    plot(f"RSI {period}", rsi, pane="lower")

    # Stateful: enter below `oversold`, stay long until above `overbought`
    state = pd.Series(np.nan, index=df.index)
    state[rsi < oversold] = 1.0
    state[rsi > overbought] = 0.0
    return state.ffill().fillna(0.0).to_numpy()
'''

BOLLINGER = '''# Bollinger Bands Mean Reversion — buy the lower band, exit at the upper band
import numpy as np
import pandas as pd

def generate_signals(df: pd.DataFrame, period=20, num_std=2.0) -> np.ndarray:
    close = df["close"]
    mid = close.rolling(int(period)).mean()
    std = close.rolling(int(period)).std()
    plot("BB mid", mid)
    plot("BB upper", mid + num_std * std)
    plot("BB lower", mid - num_std * std)
    state = pd.Series(np.nan, index=df.index)
    state[close < mid - num_std * std] = 1.0
    state[close > mid + num_std * std] = 0.0
    return state.ffill().fillna(0.0).to_numpy()
'''

MOMENTUM = '''# Rate of Change Momentum — long while the lookback return is strong
import numpy as np
import pandas as pd

def generate_signals(df: pd.DataFrame, lookback=24, entry_pct=1.0) -> np.ndarray:
    roc = df["close"].pct_change(int(lookback)) * 100
    plot(f"ROC {lookback} %", roc, pane="lower")
    state = pd.Series(np.nan, index=df.index)
    state[roc > entry_pct] = 1.0
    state[roc <= 0] = 0.0
    return state.ffill().fillna(0.0).to_numpy()
'''

VOL_ZSCORE = '''# Volatility-Normalized Z-Score (course: Extra 3, Walk Forward Optimization)
# z = (close - EMA(mean_length)) / (close * realized_vol(vol_length) * sqrt(mean_length))
# signal_mode 1 = continuation (buy z >= entry_z), 0 = fade (buy z <= -entry_z).
# Exit when |z| <= exit_z, z beyond stop_z against the trade, or after max_holding_bars.
# Use direction "Long / Short" in Properties to take both sides.
import numpy as np
import pandas as pd

def generate_signals(df: pd.DataFrame, mean_length=32, vol_length=32, entry_z=1.0,
                     signal_mode=1, exit_z=0.25, stop_z=4.0, max_holding_bars=8) -> np.ndarray:
    close = df["close"]
    mean = close.ewm(span=int(mean_length), adjust=False).mean()
    vol = close.pct_change().rolling(int(vol_length)).std(ddof=0)
    price_vol = close * vol * np.sqrt(mean_length)
    z = ((close - mean) / price_vol.replace(0, np.nan)).fillna(0.0).to_numpy()
    plot(f"EMA {mean_length}", mean)
    plot("z-score", z, pane="lower")

    n = len(z)
    out = np.zeros(n)
    pos, held = 0, 0
    warmup = int(max(mean_length, vol_length)) + 1
    for t in range(warmup, n):
        if pos != 0:
            held += 1
            against = z[t] <= -stop_z if pos > 0 else z[t] >= stop_z
            if abs(z[t]) <= exit_z or against or held >= max_holding_bars:
                pos = 0
        elif pos == 0:  # no same-bar re-entry after an exit, as in MultiCharts
            up, down = z[t] >= entry_z, z[t] <= -entry_z
            if signal_mode == 1:
                pos = 1 if up else -1 if down else 0
            else:
                pos = 1 if down else -1 if up else 0
            held = 0
        out[t] = pos
    return out
'''

TEMPLATES = [
    {"id": "sma_cross", "name": "SMA Crossover (Fast vs Slow)", "code": SMA_CROSS},
    {"id": "vol_zscore", "name": "Volatility Z-Score (course WFO strategy)", "code": VOL_ZSCORE},
    {"id": "rsi_reversion", "name": "RSI Mean Reversion", "code": RSI_REVERSION},
    {"id": "bollinger_bands", "name": "Bollinger Bands Mean-Reversion", "code": BOLLINGER},
    {"id": "momentum_roc", "name": "Momentum / Rate of Change", "code": MOMENTUM},
]

DEFAULT_STRATEGY_CODE = SMA_CROSS
RSI_STRATEGY_CODE = RSI_REVERSION


# User-saved strategies live next to the data, one JSON file: {id: {"id","name","code"}}.
import json as _json
import os as _os
import re as _re
import threading

from backend.app.data.loader import DATA_DIR as _DATA_DIR

SAVED_PATH = _os.path.join(_DATA_DIR, "strategies.json")


def load_saved():
    try:
        with open(SAVED_PATH) as fh:
            return _json.load(fh)
    except (FileNotFoundError, ValueError):
        return {}


def save_strategy(name, code):
    name = name.strip()
    if not name:
        raise ValueError("Name is required")
    sid = "user-" + (_re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "strategy")
    saved = load_saved()
    saved[sid] = {"id": sid, "name": name, "code": code, "user": True}
    _os.makedirs(_os.path.dirname(SAVED_PATH), exist_ok=True)
    tmp = f"{SAVED_PATH}.{threading.get_ident()}.tmp"  # per thread: concurrent saves do not collide
    with open(tmp, "w") as fh:
        _json.dump(saved, fh, indent=1)
    _os.replace(tmp, SAVED_PATH)
    return saved[sid]


def delete_strategy(sid):
    saved = load_saved()
    if saved.pop(sid, None) is None:
        raise KeyError(sid)
    with open(SAVED_PATH, "w") as fh:
        _json.dump(saved, fh, indent=1)
