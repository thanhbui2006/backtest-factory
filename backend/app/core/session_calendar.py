"""CME Globex equity-index session calendar on New York timestamps (every file in data/ is New York time).

Session = 18:00 ET to 17:00 ET next day; 17:00-18:00 is the daily maintenance break. A bar belongs to the session
that ends on the trade date it closes into (bars from 18:00 on carry the next calendar day). Phases, in ET:
ASIA 18:00-02:00, LONDON 02:00-09:30, NY_RTH 09:30-16:00, NY_POST 16:00-17:00, BREAK 17:00-18:00.
All columns use only the bar's own timestamp (and the contract symbol for the roll flag), so they are causal.
"""
import pandas as pd
import numpy as np

PHASES = (("ASIA", 18 * 60, 26 * 60), ("LONDON", 2 * 60, 9 * 60 + 30), ("NY_RTH", 9 * 60 + 30, 16 * 60),
          ("NY_POST", 16 * 60, 17 * 60), ("BREAK", 17 * 60, 18 * 60))


def _minutes(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    h, m = int(h), int(m)
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError(f"Bad time '{hhmm}'")
    return h * 60 + m


def _tod(ts) -> np.ndarray:
    t = pd.to_datetime(pd.Series(ts).astype(str))
    return (t.dt.hour * 60 + t.dt.minute).to_numpy()


def in_window(ts, window: str) -> np.ndarray:
    """True for bars whose open time falls in "HH:MM-HH:MM" (wraps past midnight when start > end)."""
    try:
        a, b = (_minutes(x) for x in window.split("-"))
    except Exception:
        raise ValueError(f"Flat window must look like 16:05-18:00, got '{window}'")
    m = _tod(ts)
    return (m >= a) & (m < b) if a <= b else (m >= a) | (m < b)


def last_bar_of_session(ts) -> np.ndarray:
    """True on each session's final bar. On an early-close day (holiday) it falls before any flat window, so a
    session-flat rule must close there too. Uses the calendar only (which bar starts the next session), not prices."""
    t = pd.to_datetime(pd.Series(ts).astype(str))
    m = (t.dt.hour * 60 + t.dt.minute).to_numpy()
    day = (t.dt.normalize() + pd.to_timedelta((m >= 18 * 60).astype(int), unit="D")).to_numpy()
    out = np.zeros(len(day), dtype=bool)
    out[:-1] = day[1:] != day[:-1]
    return out


def annotate(df: pd.DataFrame, flat_at: str = "16:05") -> pd.DataFrame:
    out = df.copy()
    t = pd.to_datetime(out["timestamp"].astype(str))
    m = (t.dt.hour * 60 + t.dt.minute).to_numpy()
    day = t.dt.normalize() + pd.to_timedelta((m >= 18 * 60).astype(int), unit="D")
    out["session_id"] = (day.dt.year * 10000 + day.dt.month * 100 + day.dt.day).to_numpy()
    phase = np.full(len(out), "ASIA", dtype=object)
    for name, a, b in PHASES[1:]:
        phase[(m >= a) & (m < b)] = name
    out["phase"] = phase
    out["is_rth"] = phase == "NY_RTH"
    f = _minutes(flat_at)
    out["minutes_to_flat"] = np.where(m >= 18 * 60, f + 24 * 60 - m, f - m)
    if "symbol" in out.columns:  # first session on a new contract
        first = out.groupby("session_id")["symbol"].transform("first")
        new = (first != first.shift()).to_numpy()
        new[0] = False
        out["is_roll"] = pd.Series(new, index=out.index).groupby(out["session_id"]).transform("max")
    else:
        out["is_roll"] = False
    return out
