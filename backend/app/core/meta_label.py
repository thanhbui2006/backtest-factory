"""Triple-barrier meta-labeling for intraday trades (Lopez de Prado 2018, ch. 3 and 7).

The barriers are the engine's own exits: target (upper), stop (lower), and the vertical barrier is the session
flat window or the block's own exit. So the label of a trade is simply whether the engine's trade made money after
fees and slippage: y = pnl > 0. The primary strategy picks side and timing; a logistic model on context known at
the bar BEFORE the entry estimates P(win) and keeps only trades with P above the training base rate.

Validation: expanding walk-forward folds in time; training trades whose exit is within `embargo` of the test
window start are purged (their outcome overlaps the test period). OOS AUC is tested against a permutation null
(labels shuffled inside the training folds, same pipeline), so a lucky AUC on a few hundred trades is not sold
as an edge. VIX / HMM states from the brief are not used: they are not in OHLCV data.
"""
from typing import Any, Dict, List

import numpy as np
import pandas as pd

FEAT = ["side", "vwap_dist_atr", "day_pos", "min_to_flat", "atr_ratio", "clv_relvol", "ret_30m_atr", "gap_atr"]


def _atr(h, l, c, n):
    pc = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def features(df: pd.DataFrame, trades: List[Dict[str, Any]], flat_at: int = 16 * 60 + 5) -> pd.DataFrame:
    h, l, c, o = (df[k].to_numpy(float) for k in ("high", "low", "close", "open"))
    v = df["volume"].to_numpy(float)
    t = pd.to_datetime(df["timestamp"].astype(str))
    m = (t.dt.hour * 60 + t.dt.minute).to_numpy()
    day = (t.dt.normalize() + pd.to_timedelta((m >= 18 * 60).astype(int), unit="D")).to_numpy()
    tp = (h + l + c) / 3.0
    num = pd.Series(tp * v).groupby(day).cumsum().to_numpy()
    den = pd.Series(v).groupby(day).cumsum().to_numpy()
    vwap = num / np.where(den > 0, den, 1.0)
    dhi = pd.Series(h).groupby(day).cummax().to_numpy()
    dlo = pd.Series(l).groupby(day).cummin().to_numpy()
    a14, a5, a50 = _atr(h, l, c, 14), _atr(h, l, c, 5), _atr(h, l, c, 50)
    clv = np.where(h > l, ((c - l) - (h - c)) / np.where(h > l, h - l, 1.0), 0.0)
    relv = v / pd.Series(v).rolling(20 * 78, min_periods=100).median().shift(1).to_numpy()
    first = pd.Series(o).groupby(day).transform("first").to_numpy()
    prev_close = pd.Series(c).groupby(day).last().shift(1).reindex(day).to_numpy()
    pos = {int(u): i for i, u in enumerate(df["unix_time"].to_numpy())}
    rows = []
    for tr in trades:
        i = pos.get(int(tr["entry_unix"]))
        if i is None or i < 7 or tr.get("open"):
            continue
        j, s = i - 1, (1.0 if tr["side"] == "BUY" else -1.0)
        rng = dhi[j] - dlo[j]
        rows.append({"side": s, "vwap_dist_atr": s * (c[j] - vwap[j]) / a14[j],
                     "day_pos": s * (2 * (c[j] - dlo[j]) / rng - 1) if rng > 0 else 0.0,
                     "min_to_flat": float((flat_at - m[i]) % (24 * 60)), "atr_ratio": a5[j] / a50[j],
                     "clv_relvol": s * clv[j] * relv[j], "ret_30m_atr": s * (c[j] - c[j - 6]) / a14[j],
                     "gap_atr": s * (first[j] - prev_close[j]) / a14[j],
                     "y": int(tr["pnl"] > 0), "pnl": float(tr["pnl"]),
                     "entry_unix": int(tr["entry_unix"]), "exit_unix": int(tr["exit_unix"])})
    f = pd.DataFrame(rows)
    return f.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True) if len(f) else f


def purged_folds(entry: np.ndarray, exit_: np.ndarray, n_folds: int = 5, embargo: int = 86_400):
    """Expanding walk-forward: test blocks are consecutive chunks of the later trades; training = earlier trades whose
    exit + embargo is before the test block's first entry."""
    n = len(entry)
    edges = np.linspace(n // (n_folds + 1), n, n_folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        te = np.arange(a, b)
        tr = np.flatnonzero(exit_[:a] + embargo <= entry[a])
        if len(tr) >= 20 and len(te):
            yield tr, te


def _oos_scores(X, y, folds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.full(len(y), np.nan)
    keep = np.zeros(len(y), dtype=bool)
    for tr, te in folds:
        if len(set(y[tr])) < 2:
            continue
        mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5)).fit(X[tr], y[tr])
        p[te] = mdl.predict_proba(X[te])[:, 1]
        keep[te] = p[te] > y[tr].mean()  # threshold = training base win rate
    return p, keep


def _auc(y, p):
    from scipy.stats import rankdata
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def meta_label(df, trades, n_folds=5, n_perm=200, seed=0) -> Dict[str, Any]:
    f = features(df, trades)
    if len(f) < 120:
        return {"error": f"{len(f)} trades with features; meta-labeling needs >= 120"}
    f = f.sort_values("entry_unix").reset_index(drop=True)
    X, y = f[FEAT].to_numpy(), f["y"].to_numpy()
    folds = list(purged_folds(f["entry_unix"].to_numpy(), f["exit_unix"].to_numpy(), n_folds))
    p, keep = _oos_scores(X, y, folds)
    m = np.isfinite(p)
    auc = _auc(y[m], p[m])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for tr, _te in folds:
            yp[tr] = rng.permutation(yp[tr])
        pp, _ = _oos_scores(X, yp, folds)
        null.append(_auc(y[m], pp[m]))
    pval = float((np.sum(np.asarray(null) >= auc) + 1) / (len(null) + 1))
    pnl = f["pnl"].to_numpy()
    kept = pnl[m & keep]
    return {"trades": int(m.sum()), "auc": round(auc, 4), "p_value": round(pval, 4),
            "base_win_rate": round(float(y[m].mean()), 4),
            "all_pnl": round(float(pnl[m].sum()), 2), "kept_trades": int((m & keep).sum()),
            "kept_pnl": round(float(kept.sum()), 2), "kept_win_rate": round(float((kept > 0).mean()), 4) if len(kept) else None,
            "verdict": "filter adds value" if pval < 0.05 and kept.sum() > pnl[m].sum() else "no evidence"}
