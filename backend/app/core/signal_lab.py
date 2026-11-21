"""Signal lab: find fast-decaying signals and say whether each one is tradable alone or only informational.

Zarattini & Pagani (2026, "Improving Performance with Fast Alphas") separate monetizable alpha (survives costs when
traded alone) from informational alpha (predicts, but its edge per trade is below the cost of trading it, so it is
only worth using to time another strategy's orders). For every signal and horizon h this measures, on bars known at
the close of bar t:
    x_t = sign(s_t) * (close[t+h] - close[t]) / tick        (ticks, same session only)
mean(x) > 0: the signal continues (momentum); < 0: it reverses. Significance uses Newey-West standard errors (at
least h lags since the h-bar windows overlap, and the automatic bandwidth) and Benjamini-Hochberg FDR over every
signal x horizon tested.
Caveat: on 1-minute closes part of any one-bar reversal is bid-ask bounce (Roll 1984): the last trade alternates
between bid and ask. A market order cannot capture it; a resting limit order partly can. Treat reversals at h = 1
on the finest bars as an upper bound.
"""
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app.core.strategy_engine import add_liquidity_columns, wilder_atr

HORIZONS = (1, 2, 3, 5, 10)


def _streak(o, c):
    """Signed length of the current run of same-direction bars (+3 = three up bars in a row)."""
    d = np.sign(c - o)
    out = np.zeros(len(d))
    for i in range(len(d)):
        if d[i] != 0 and i and np.sign(out[i - 1]) == d[i]:
            out[i] = out[i - 1] + d[i]
        else:
            out[i] = d[i]
    return out


def signals(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Each value is known at the close of its bar. NaN = no signal on that bar."""
    o, h, l, c, v = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume"))
    day = df["trade_day"].to_numpy()
    rng = h - l
    atr = wilder_atr(h.copy(), l, c, 14)
    streak = _streak(o, c)
    # session VWAP from typical price
    tp = (h + l + c) / 3
    new = np.r_[True, day[1:] != day[:-1]]
    grp = np.cumsum(new)
    pv = pd.Series(tp * v).groupby(grp).cumsum().to_numpy()
    vv = pd.Series(v).groupby(grp).cumsum().to_numpy()
    vwap = np.divide(pv, vv, out=np.full(len(c), np.nan), where=vv > 0)
    vol_mean = pd.Series(v).rolling(20, min_periods=20).mean().shift(1).to_numpy()
    out = {
        "last_bar": np.sign(c - o),                                                     # paper's N = 1
        "streak_2": np.where(np.abs(streak) >= 2, np.sign(streak), np.nan),
        "streak_3": np.where(np.abs(streak) >= 3, np.sign(streak), np.nan),
        "streak_4": np.where(np.abs(streak) >= 4, np.sign(streak), np.nan),
        "close_location": np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1) - 0.5, np.nan),  # >0 closes near the high
        "vwap_distance": (c - vwap) / atr,
        "volume_spike": np.where(v > 2 * vol_mean, np.sign(c - o), np.nan),             # direction of a high-volume bar
    }
    if v.sum() == 0:  # indexes (VIX) carry no volume
        out.pop("volume_spike")
    return out


def _newey_west_t(x: np.ndarray, lags: int) -> float:
    n = len(x)
    if n < 30:
        return float("nan")
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(var / n)) if var > 0 else float("nan")


def _bh(p: List[float]) -> List[float]:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = p[order] * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out.tolist()


def _norm_p(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else 1.0


def scan(df: pd.DataFrame, tick: float, cost_ticks: float, horizons=HORIZONS, alpha: float = 0.05) -> Dict[str, Any]:
    """cost_ticks: one round turn (commission + slippage both sides) in ticks, for the tradability verdict."""
    c = df["close"].to_numpy(dtype=float)
    day = df["trade_day"].to_numpy()
    rows = []
    for name, s in signals(df).items():
        for hz in horizons:
            fwd = np.full(len(c), np.nan)
            fwd[:-hz] = (c[hz:] - c[:-hz]) / tick
            fwd[:-hz][day[hz:] != day[:-hz]] = np.nan                    # never across a session break
            ok = np.isfinite(s) & np.isfinite(fwd) & (s != 0)
            x = np.sign(s[ok]) * fwd[ok]
            if len(x) < 30:
                continue
            # at least the h-1 overlap lags, and the Newey-West (1994) automatic bandwidth 4 (n/100)^(2/9)
            t = _newey_west_t(x, max(hz, int(4 * (len(x) / 100) ** (2 / 9))))
            rows.append({"signal": name, "horizon": hz, "n": int(len(x)), "per_day": round(len(x) / max(1, len(np.unique(day))), 2),
                         "mean_ticks": round(float(x.mean()), 4), "t": round(t, 2) if np.isfinite(t) else None, "p": _norm_p(t),
                         "hit_pct": round(100.0 * float(np.mean(x > 0)), 2)})
    for r, q in zip(rows, _bh([r["p"] for r in rows])):
        r["q"] = q
        edge = abs(r["mean_ticks"])  # trading it the profitable way round (with or against the signal)
        r["direction"] = "momentum" if r["mean_ticks"] > 0 else "reversal"
        r["class"] = ("noise" if q >= alpha else "monetizable" if edge > cost_ticks else "informational")
        r["p"], r["q"] = round(r["p"], 6), round(q, 6)
    return {"bars": len(df), "days": int(len(np.unique(day))), "tick": tick, "cost_ticks": round(cost_ticks, 3),
            "alpha": alpha, "tests": len(rows), "rows": rows}


def cost_in_ticks(settings: Dict[str, Any], price: float, df: Optional[pd.DataFrame] = None) -> float:
    """Round-turn cost of one contract in ticks: two commissions and two slippages. Range and impact slippage
    vary by bar: their median over `df` is used."""
    tick, pv = settings["tick_size"], settings["point_value"]
    tick_value = tick * pv
    ct, cv = settings["commission_type"], settings["commission_value"]
    comm = {"cash_per_contract": cv, "cash_per_order": cv, "percent": price * pv * cv / 100.0}.get(ct, 0.0)
    kind = settings["slippage_type"]
    if kind == "ticks":
        slip = settings["slippage_value"]
    elif kind == "percent":
        slip = price * settings["slippage_value"] / 100.0 / tick
    else:
        if df is None:
            raise ValueError(f"{kind} slippage needs the data to estimate its cost")
        if kind == "range":
            pts = float((df["high"] - df["low"]).median()) * settings["slippage_value"] / 100.0
        else:
            liq = add_liquidity_columns(df)
            pts = float((settings["slippage_value"] * liq["liq_sigma"] * np.sqrt(1.0 / liq["liq_adv"])).median())
        slip = pts / tick
    return 2 * comm / tick_value + 2 * slip if tick_value > 0 else float("nan")
