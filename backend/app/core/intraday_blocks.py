"""Intraday / swing futures signal blocks on OHLCV in New York time.

Each block returns a target position per bar in {-1, 0, +1}; the Test engine (StrategyEngine) executes it with
the exit geometry (stop / target in ATR, session flat window, $ risk sizing). Rules that keep them honest:
- causal: a bar's target uses that bar and earlier ones only (per-session cumulative sums, previous-session
  levels, rolling windows); tests cut the data mid-session and require identical past targets;
- price-level free: only differences and ratios of prices, so a back-adjustment shift changes nothing;
- intraday blocks are flat outside their window and from 16:00, so nothing is carried into the next session.

Mechanisms and sources:
  orb            opening-range breakout (Crabel 1990; Zarattini, Barbon & Aziz 2024, "Can day trading really be
                 profitable?" on QQQ 5-minute ORB); or_min = 60 is the Initial Balance (Dalton, Mind over Markets).
  vwap_trend     trade with the session VWAP slope (Zarattini & Aziz 2023, VWAP trend on QQQ/TQQQ).
  vwap_revert    fade a stretch of k standard deviations from VWAP, exit at VWAP (Berkowitz, Logue & Noser 1988
                 VWAP as the fair-price benchmark; mean reversion around it in balanced days).
  sweep          prior RTH high/low taken out then rejected (stop-run reversal; Osler 2003, stop-loss clustering
                 at round levels and prior extremes).
  gap_fill       fade a moderate overnight gap toward the prior RTH close (gap-fill tendency of index futures,
                 bounded by gap size in ATR).
  squeeze        range compression then breakout (volatility clustering; Bollinger/Keltner squeeze).
  last_half_hour first half-hour return predicts the last half-hour (Gao, Han, Li & Zhou 2018, JFE).
  swing_pullback multi-day EMA trend, enter on a pullback to the fast EMA, may hold overnight (Moskowitz, Ooi &
                 Pedersen 2012 trend premium at swing horizon).
"""
from typing import Any, Dict

import numpy as np
import pandas as pd

RTH_OPEN, RTH_CLOSE, LAST_ENTRY = 9 * 60 + 30, 16 * 60, 16 * 60  # flat by 16:05 ET (Topstep/MFFU cut at 16:10)


def _ctx(df: pd.DataFrame) -> Dict[str, Any]:
    t = pd.to_datetime(df["timestamp"].astype(str))
    m = (t.dt.hour * 60 + t.dt.minute).to_numpy()
    day = (t.dt.normalize() + pd.to_timedelta((m >= 18 * 60).astype(int), unit="D")).to_numpy()
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = df["volume"].to_numpy(float) if "volume" in df else np.ones(len(df))
    rth = (m >= RTH_OPEN) & (m < RTH_CLOSE)
    return {"m": m, "day": day, "o": o, "h": h, "l": l, "c": c, "v": v, "rth": rth, "n": len(df)}


def _by_day(x: np.ndarray, day: np.ndarray, how: str) -> np.ndarray:
    return getattr(pd.Series(x).groupby(day), how)().to_numpy()


def _prev_rth(x: Dict[str, Any], col: str, how: str) -> np.ndarray:
    """Previous session's RTH max/min/last of a column, broadcast to every bar of the current session."""
    s = pd.Series(np.where(x["rth"], x[col], np.nan))
    per = getattr(s.groupby(x["day"]), how)()
    prev = per.shift(1)
    return prev.reindex(x["day"]).to_numpy()


def _hold(entry: np.ndarray, exit_: np.ndarray, day: np.ndarray, overnight: bool = False) -> np.ndarray:
    """State machine: a non-zero entry opens that side; exit_ (bool) or a new session (unless overnight) closes."""
    out = np.zeros(len(entry), dtype=np.int8)
    pos, last_day = 0, None
    for i in range(len(entry)):
        if not overnight and day[i] != last_day:
            pos, last_day = 0, day[i]
        if pos != 0 and exit_[i]:
            pos = 0
        if entry[i] != 0:
            pos = int(entry[i])
        out[i] = pos
    return out


def _atr(x, n):
    pc = np.concatenate(([x["c"][0]], x["c"][:-1]))
    tr = np.maximum(x["h"] - x["l"], np.maximum(np.abs(x["h"] - pc), np.abs(x["l"] - pc)))
    return pd.Series(tr).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def orb(x, or_min=30, last_entry=12 * 60):
    m, day = x["m"], x["day"]
    in_or = (m >= RTH_OPEN) & (m < RTH_OPEN + or_min)
    hi = pd.Series(np.where(in_or, x["h"], np.nan)).groupby(day).cummax().groupby(day).ffill().to_numpy()
    lo = pd.Series(np.where(in_or, x["l"], np.nan)).groupby(day).cummin().groupby(day).ffill().to_numpy()
    after = (m >= RTH_OPEN + or_min) & (m < last_entry)
    e = np.where(after & (x["c"] > hi), 1, np.where(after & (x["c"] < lo), -1, 0))
    first = pd.Series(e != 0).groupby(day).cumsum().to_numpy() == 1  # one trade per session: the first break
    return _hold(np.where(first & (e != 0), e, 0), m >= LAST_ENTRY, day)


def vwap_trend(x, slope_n=12):
    m, day, c = x["m"], x["day"], x["c"]
    tp = (x["h"] + x["l"] + c) / 3.0
    rth = x["rth"]
    w = np.where(rth, x["v"], 0.0)
    num = pd.Series(w * tp).groupby(day).cumsum().to_numpy()
    den = pd.Series(w).groupby(day).cumsum().to_numpy()
    vw = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    slope = vw - pd.Series(vw).groupby(day).shift(slope_n).to_numpy()
    ok = rth & (m < 15 * 60 + 30) & np.isfinite(slope)
    side = np.where(ok & (c > vw) & (slope > 0), 1, np.where(ok & (c < vw) & (slope < 0), -1, 0))
    prev = pd.Series(side).groupby(day).shift(1).fillna(0).to_numpy()
    flip = side != prev
    return _hold(np.where(flip, side, 0), (m >= LAST_ENTRY) | ~rth, day)


def vwap_revert(x, k=2.0):
    m, day, c = x["m"], x["day"], x["c"]
    tp = (x["h"] + x["l"] + c) / 3.0
    rth = x["rth"]
    w = np.where(rth, x["v"], 0.0)
    num = pd.Series(w * tp).groupby(day).cumsum().to_numpy()
    den = pd.Series(w).groupby(day).cumsum().to_numpy()
    vw = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    d = pd.Series(np.where(rth, c - vw, np.nan))
    sd = d.groupby(day).transform(lambda s: s.expanding(min_periods=12).std()).to_numpy()
    z = d.to_numpy() / sd
    ok = rth & (m < 15 * 60 + 30) & np.isfinite(z)
    e = np.where(ok & (z > k), -1, np.where(ok & (z < -k), 1, 0))
    cross = ~np.isfinite(z) | (np.abs(z) < 0.25)
    return _hold(e, cross | (m >= LAST_ENTRY), day)


def sweep(x, last_entry=13 * 60):
    m, day = x["m"], x["day"]
    ph, pl = _prev_rth(x, "h", "max"), _prev_rth(x, "l", "min")
    ok = x["rth"] & (m < last_entry) & np.isfinite(ph)
    e = np.where(ok & (x["h"] > ph) & (x["c"] < ph), -1, np.where(ok & (x["l"] < pl) & (x["c"] > pl), 1, 0))
    first = pd.Series(e != 0).groupby(day).cumsum().to_numpy() == 1
    return _hold(np.where(first & (e != 0), e, 0), m >= LAST_ENTRY, day)


def gap_fill(x, max_gap_atr=1.2):
    m, day = x["m"], x["day"]
    pclose = _prev_rth(x, "c", "last")
    rng = pd.Series(np.where(x["rth"], x["h"], np.nan)).groupby(day).max() - \
        pd.Series(np.where(x["rth"], x["l"], np.nan)).groupby(day).min()
    atr_d = rng.rolling(14, min_periods=5).mean().shift(1).reindex(day).to_numpy()  # past sessions only
    first_bar = x["rth"] & (m == RTH_OPEN)
    gap = x["o"] - pclose
    ok = first_bar & np.isfinite(atr_d) & (np.abs(gap) >= 0.1 * atr_d) & (np.abs(gap) <= max_gap_atr * atr_d)
    e = np.where(ok, -np.sign(gap), 0).astype(int)
    filled = (x["l"] <= pclose) & (x["h"] >= pclose)
    return _hold(e, filled | (m >= 11 * 60) | (m >= LAST_ENTRY), day)


def squeeze(x, ratio=0.7, n=12):
    m, day = x["m"], x["day"]
    r = _atr(x, 5) / _atr(x, 50)
    sq = pd.Series(r < ratio).rolling(6, min_periods=1).max().to_numpy() > 0
    hi = pd.Series(x["h"]).rolling(n).max().shift(1).to_numpy()
    lo = pd.Series(x["l"]).rolling(n).min().shift(1).to_numpy()
    ok = sq & (m < 15 * 60 + 30) & ((m >= 18 * 60) | (m < LAST_ENTRY - 60))
    e = np.where(ok & (x["c"] > hi), 1, np.where(ok & (x["c"] < lo), -1, 0))
    return _hold(e, m >= LAST_ENTRY, day)


def last_half_hour(x, start=15 * 60 + 30):
    m, day, c = x["m"], x["day"], x["c"]
    pclose = _prev_rth(x, "c", "last")
    at10 = pd.Series(np.where(m == 9 * 60 + 55, c, np.nan)).groupby(day).ffill().to_numpy()  # close of the 9:55 bar
    side = np.sign(at10 - pclose)
    win = (m >= start) & (m < RTH_CLOSE)
    return np.where(win & np.isfinite(side), side, 0).astype(np.int8)


def swing_pullback(x, slow=780, fast=20):
    c = x["c"]
    es = pd.Series(c).ewm(span=slow, adjust=False).mean().to_numpy()
    ef = pd.Series(c).ewm(span=fast, adjust=False).mean().to_numpy()
    trend = np.sign(es - np.concatenate(([es[0]], es[:-1])))
    warm = np.arange(len(c)) >= slow
    e = np.where(warm & (trend > 0) & (x["l"] <= ef) & (c > ef), 1,
                 np.where(warm & (trend < 0) & (x["h"] >= ef) & (c < ef), -1, 0))
    flipped = np.concatenate(([False], trend[1:] != trend[:-1]))
    return _hold(e, flipped, x["day"], overnight=True)


BLOCKS: Dict[str, Dict[str, Any]] = {
    "orb": {"fn": orb, "rth_only": True, "family": "breakout", "grid": {"or_min": [15, 30, 60]}},
    "vwap_trend": {"fn": vwap_trend, "rth_only": True, "family": "trend", "grid": {"slope_n": [6, 12, 24]}},
    "vwap_revert": {"fn": vwap_revert, "rth_only": True, "family": "reversion", "grid": {"k": [1.5, 2.0, 2.5]}},
    "sweep": {"fn": sweep, "rth_only": True, "family": "reversion", "grid": {"last_entry": [11 * 60, 13 * 60, 15 * 60]}},
    "gap_fill": {"fn": gap_fill, "rth_only": True, "family": "reversion", "grid": {"max_gap_atr": [0.6, 1.2, 2.0]}},
    "squeeze": {"fn": squeeze, "family": "breakout", "grid": {"ratio": [0.6, 0.7, 0.8]}},
    "last_half_hour": {"fn": last_half_hour, "rth_only": True, "family": "seasonality", "grid": {"start": [15 * 60, 15 * 60 + 30]}},
    "swing_pullback": {"fn": swing_pullback, "family": "trend", "swing": True, "grid": {"slow": [390, 780, 1560]}},
}

GATES = ("none", "rth", "high_vol", "low_vol")


def _gate_entries(t: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Refuse new positions on bars outside the gate; a held position keeps its side until the block exits."""
    out = np.zeros_like(t)
    pos = 0
    for i in range(len(t)):
        if t[i] == 0:
            pos = 0
        elif t[i] != pos and allowed[i]:
            pos = t[i]
        elif t[i] != pos:
            pos = 0
        out[i] = pos
    return out


def target(name: str, df: pd.DataFrame, gate: str = "none", **params) -> np.ndarray:
    x = _ctx(df)
    t = np.asarray(BLOCKS[name]["fn"](x, **params), dtype=np.int8)
    if gate == "none":
        return t
    if gate == "rth":
        allowed = x["rth"]
    else:  # ATR of 5-minute bars against its median over the previous ~20 sessions (causal)
        a = _atr(x, 14)
        med = pd.Series(a).rolling(20 * 78, min_periods=200).median().shift(1).to_numpy()
        allowed = (a > med) if gate == "high_vol" else (a <= med)
    return _gate_entries(t, allowed)
