"""H5/H6 (docs/preregistration-2026-11-19.md addendum): what each data level keeps, and whether flow predicts.
Input: the 1-minute CSV from lob_features.py (all levels derived from the same MBO)."""
import math
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.stats import norm

from backend.app.core.hypotheses import holm, nw_ols, p_one_sided


def features(df: pd.DataFrame, tick: float) -> pd.DataFrame:
    d = df.copy()
    d["day"] = pd.to_datetime(d["t"], unit="s").dt.normalize()
    d["dp"] = (d["mid1"] - d["mid0"]) / tick
    d["mlofi"] = d[[f"ofi{m}" for m in range(1, 6)]].sum(axis=1)       # equal weights, levels 1..5
    d["tape"] = d["buy_vol"] - d["sell_vol"]
    dc = d.groupby("day")["close"].diff()
    sd_prev = dc.groupby(d["day"]).std().shift(1)                        # previous day's sigma: no look-ahead
    sig = d["day"].map(sd_prev)
    d["bvc"] = d["volume"] * (2 * norm.cdf(dc / sig) - 1)                # Easley, Lopez de Prado, O'Hara 2012
    rng = (d["high"] - d["low"]).replace(0, np.nan)
    d["clv"] = (((d["close"] - d["low"]) - (d["high"] - d["close"])) / rng * d["volume"]).fillna(0.0)
    return d.dropna(subset=["bvc", "dp"])


def r2(y, x):
    x = np.asarray(x, float); y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(x)), x]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return 1 - e.var() / y.var()


def h5(d: pd.DataFrame, reps: int = 2000, seed: int = 0) -> Dict[str, Any]:
    names = {"L2 · MLOFI 1-5": "mlofi", "L1 · OFI best quotes": "ofi1", "L1 · tape (aggressor)": "tape",
             "Nến · BVC": "bvc", "Nến · CLV": "clv"}
    full = {k: float(r2(d["dp"], d[c])) for k, c in names.items()}
    d = d.reset_index(drop=True)
    g = list(d.groupby("day").indices.values()); days = np.arange(len(g))
    rng = np.random.default_rng(seed)
    ra, rb = np.empty(reps), np.empty(reps)
    for i in range(reps):
        idx = np.concatenate([g[x] for x in rng.choice(days, len(days))])
        s = d.iloc[idx]
        r_l2, r_l1 = r2(s["dp"], s["mlofi"]), r2(s["dp"], s["ofi1"])
        r_bar = max(r2(s["dp"], s["bvc"]), r2(s["dp"], s["clv"]))
        ra[i] = r_l1 / r_l2; rb[i] = r_bar / r_l1
    ratio_a = full["L1 · OFI best quotes"] / full["L2 · MLOFI 1-5"]
    ratio_b = max(full["Nến · BVC"], full["Nến · CLV"]) / full["L1 · OFI best quotes"]
    return {"r2": full, "ratio_l1_l2": ratio_a, "ratio_l1_l2_lo95": float(np.quantile(ra, 0.05)),
            "ratio_bar_l1": ratio_b, "ratio_bar_l1_hi95": float(np.quantile(rb, 0.95)),
            "h5a": bool(np.quantile(ra, 0.05) >= 0.9), "h5b": bool(np.quantile(rb, 0.95) < 0.5),
            "days": int(len(days)), "minutes": int(len(d))}


def h6(d: pd.DataFrame, cost_ticks: float = 1.0) -> Dict[str, Any]:
    """Fit dp_{t+1} = a + b * x_t on the first half of days, evaluate on the second half (same day only)."""
    d = d.sort_values("t").copy()
    d["dp_next"] = d.groupby("day")["dp"].shift(-1)
    d = d.dropna(subset=["dp_next"])
    days = np.sort(d["day"].unique()); cut = days[len(days) // 2]
    tr, te = d[d["day"] < cut], d[d["day"] >= cut]
    out = {}
    for name, c in {"L1 · OFI": "ofi1", "L1 · tape": "tape", "Nến · BVC": "bvc"}.items():
        X = np.column_stack([np.ones(len(tr)), tr[c]])
        b, *_ = np.linalg.lstsq(X, tr["dp_next"].to_numpy(), rcond=None)
        pred = b[0] + b[1] * te[c].to_numpy()
        y = te["dp_next"].to_numpy()
        oos_r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - tr["dp_next"].mean()) ** 2)
        sgn = np.sign(b[1]) * np.sign(te[c].to_numpy())
        edge = sgn * y                                                    # ticks per minute traded (gross)
        r = nw_ols(y, np.column_stack([np.ones(len(te)), te[c]]), lags=5)
        t_oos = r["t"][1] * np.sign(b[1])
        out[name] = {"b_train": float(b[1]), "oos_r2": float(oos_r2), "edge_ticks": float(edge.mean()),
                     "t_oos": float(t_oos), "p": p_one_sided(t_oos),
                     "pass": bool(oos_r2 > 0 and edge.mean() > cost_ticks)}
    return {"by_feature": out, "train_days": int((days < cut).sum()), "test_days": int((days >= cut).sum())}
