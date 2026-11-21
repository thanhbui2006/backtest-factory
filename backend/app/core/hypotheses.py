"""Pre-registered hypothesis tests (docs/preregistration-2026-11-19.md). Statistics only; no tuning happens here."""
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm

from backend.app.core.confidence import optimal_block


# ---------- statistics ----------
def ols(y, X):
    X = np.asarray(X, float); y = np.asarray(y, float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def nw_ols(y, X, lags: int) -> Dict[str, Any]:
    """OLS with Newey-West (Bartlett kernel) HAC covariance."""
    X = np.asarray(X, float); b, e = ols(y, X); n = len(e)
    XtX_inv = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    r2 = 1 - e.var() / np.var(y)
    return {"b": b, "se": se, "t": b / se, "r2": float(r2), "n": int(n)}


def cluster_ols(y, X, groups) -> Dict[str, Any]:
    """OLS with standard errors clustered by group (Liang-Zeger), small-sample factor G/(G-1)·(n-1)/(n-k)."""
    X = np.asarray(X, float); b, e = ols(y, X); n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    g = pd.Series(range(n)).groupby(np.asarray(groups)).indices
    S = np.zeros((k, k))
    for idx in g.values():
        s = X[idx].T @ e[idx]
        S += np.outer(s, s)
    G = len(g)
    V = XtX_inv @ S @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    return {"b": b, "se": se, "t": b / se, "n": int(n), "clusters": int(G), "r2": float(1 - e.var() / np.var(y))}


def p_one_sided(t: float) -> float:
    return float(norm.sf(t))


def stationary_bootstrap_idx(n: int, block: float, reps: int, rng) -> np.ndarray:
    """Politis & Romano (1994): blocks start uniformly, length ~ Geometric(1/block), wrapping around."""
    p = 1.0 / block
    out = np.empty((reps, n), dtype=np.int64)
    for r in range(reps):
        i = rng.integers(n)
        new = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for t in range(n):
            if t and not new[t]:
                i = (i + 1) % n
            else:
                i = starts[t] if t else i
            out[r, t] = i
    return out


def cvar(x: np.ndarray, q: float = 0.05) -> float:
    """Mean of the worst q fraction (a negative number for losses)."""
    s = np.sort(np.asarray(x, float)); k = max(1, int(math.floor(q * len(s))))
    return float(s[:k].mean())


def holm(pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Holm (1979) step-down: adjusted p_(i) = max_{j<=i} min(1, (m-j+1) p_(j))."""
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); run = 0.0; out = {}
    for j, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - j) * p))
        out[k] = {"p": p, "p_holm": run, "reject": run < alpha}
    return out


# ---------- H1, H2 (daily, from the hybrid grid) ----------
def h1_convexity(tsmom_daily: pd.Series, es_daily: pd.Series) -> Dict[str, Any]:
    m = pd.DataFrame({"y": tsmom_daily, "x": es_daily}).dropna()
    mo = m.groupby(m.index.to_period("M")).sum()
    X = np.column_stack([np.ones(len(mo)), mo["x"], mo["x"] ** 2])
    r = nw_ols(mo["y"].to_numpy(), X, lags=3)
    return {"a": float(r["b"][0]), "b": float(r["b"][1]), "c": float(r["b"][2]), "t_c": float(r["t"][2]),
            "p": p_one_sided(r["t"][2]), "n_months": r["n"], "r2": r["r2"],
            "scatter": [[float(a), float(b)] for a, b in zip(mo["x"], mo["y"])]}


def h2_max_sizing(base: pd.Series, alt: pd.Series, reps: int = 5000, seed: int = 0) -> Dict[str, Any]:
    d = pd.DataFrame({"b": base, "a": alt}).dropna()
    xb, xa = d["b"].to_numpy(), d["a"].to_numpy()
    sr = lambda x: x.mean() / x.std(ddof=1) * math.sqrt(261)
    obs_tail = cvar(xa) - cvar(xb)                 # > 0 means the alternative loses less in its worst 5%
    obs_sr = sr(xa) - sr(xb)
    block = max(1.0, float(optimal_block(xb - xa)))
    rng = np.random.default_rng(seed)
    tails, srs = np.empty(reps), np.empty(reps)
    for r in range(reps):
        i = stationary_bootstrap_idx(len(xb), block, 1, rng)[0]
        tails[r] = cvar(xa[i]) - cvar(xb[i]); srs[r] = sr(xa[i]) - sr(xb[i])
    # one-sided p from the centred bootstrap distribution
    p_tail = float(np.mean(tails - obs_tail >= obs_tail))
    p_sr = float(np.mean(srs - obs_sr >= obs_sr + 0.10))          # H0: diff <= -0.10
    return {"cvar_base": cvar(xb), "cvar_alt": cvar(xa), "tail_gain": obs_tail, "p_tail": p_tail,
            "sharpe_base": sr(xb), "sharpe_alt": sr(xa), "sharpe_diff": obs_sr, "p_noninf": p_sr,
            "block": block, "reps": reps,
            "maxdd_base": float((d["b"].cumsum() - d["b"].cumsum().cummax()).min()),
            "maxdd_alt": float((d["a"].cumsum() - d["a"].cumsum().cummax()).min())}


# ---------- H3 (intraday momentum) ----------
def intraday_frame(path: str) -> pd.DataFrame:
    """Per RTH day: r_first = ln(P_10:00 / P_prev 16:00), r_last = ln(P_16:00 / P_15:30), rv = daily 1-min RV.
    Timestamps are bar starts; the file runs 09:30-16:59 ET (futures day session). P_10:00 = close of the 09:59
    bar, P_15:30 = close of 15:29, P_16:00 = close of 15:59 (the equity cash close, as in Gao et al.). Days with
    bars before 09:30 (bad session labels) or missing any of those bars (half days) are dropped."""
    d = pd.read_csv(path, parse_dates=["timestamp"])
    d["day"] = d["timestamp"].dt.normalize(); d["hm"] = d["timestamp"].dt.strftime("%H:%M")
    bad = d.groupby("day")["hm"].agg(lambda s: (s < "09:30").any())
    d = d[~d["day"].isin(bad[bad].index)]
    piv = d[d["hm"].isin(["09:59", "15:29", "15:59"])].pivot_table(index="day", columns="hm", values="close", aggfunc="last")
    d = d[d["hm"] <= "15:59"]                                          # cash session only from here on
    lr = np.log(d["close"]).groupby(d["day"]).diff()
    rv = np.sqrt((lr ** 2).groupby(d["day"]).sum())
    f = piv.dropna().copy()
    f["prev_close"] = piv["15:59"].shift(1).reindex(f.index)          # previous RTH day in the full calendar
    f = f.dropna()
    f["r_first"] = np.log(f["09:59"] / f["prev_close"])
    f["r_last"] = np.log(f["15:59"] / f["15:29"])
    f["rv"] = rv.reindex(f.index)
    m22 = f["rv"].rolling(22).mean().shift(1)                          # known before the open
    f["high"] = (m22 > m22.expanding().median()).astype(float).where(m22.notna())
    return f.dropna()


def h3_intraday(frames: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    per = {}
    for k, f in frames.items():
        r = nw_ols(f["r_last"].to_numpy(), np.column_stack([np.ones(len(f)), f["r_first"]]), lags=5)
        per[k] = {"b": float(r["b"][1]), "t": float(r["t"][1]), "r2": r["r2"], "n": r["n"]}
    P = pd.concat([f.assign(sym=k) for k, f in frames.items()])
    groups = P.index.astype("int64")
    a = cluster_ols(P["r_last"].to_numpy(), np.column_stack([np.ones(len(P)), P["r_first"]]), groups)
    b = cluster_ols(P["r_last"].to_numpy(), np.column_stack([np.ones(len(P)), P["r_first"], P["r_first"] * P["high"], P["high"]]), groups)
    # Gao et al. timing rule as a descriptive check (not a pre-registered test): trade the last half-hour in the
    # direction of the first, per instrument, before costs
    timing = {k: float(np.sign(f["r_first"]) @ f["r_last"] / len(f) / (np.sign(f["r_first"]) * f["r_last"]).std() * math.sqrt(252))
              for k, f in frames.items()}
    return {"per_symbol": per, "pooled_b": float(a["b"][1]), "pooled_t": float(a["t"][1]), "p_a": p_one_sided(a["t"][1]),
            "inter_d": float(b["b"][2]), "inter_t": float(b["t"][2]), "p_b": p_one_sided(b["t"][2]),
            "b_low": float(b["b"][1]), "b_high": float(b["b"][1] + b["b"][2]), "clusters": a["clusters"], "n": a["n"],
            "timing_sharpe_gross": timing}


# ---------- H4 (ZN OFI) ----------
def h4_ofi(df: pd.DataFrame) -> Dict[str, Any]:
    d = df[(df["n"] > 0)].copy()
    r = nw_ols(d["dp_ticks"].to_numpy(), np.column_stack([np.ones(len(d)), d["ofi"]]), lags=6)
    ti = nw_ols(d["dp_ticks"].to_numpy(), np.column_stack([np.ones(len(d)), d["trade_imb"]]), lags=6)
    d["half"] = (pd.to_datetime(d["t"], unit="ns").dt.floor("30min"))
    betas = []
    for _, g in d.groupby("half"):
        if len(g) >= 60 and g["ofi"].std() > 0:
            bb, _ = ols(g["dp_ticks"].to_numpy(), np.column_stack([np.ones(len(g)), g["ofi"]]))
            if bb[1] > 0:
                betas.append((float(g["depth"].mean()), float(bb[1])))
    lam = None
    if len(betas) > 10:
        B = np.array(betas)
        lb, _ = ols(np.log(B[:, 1]), np.column_stack([np.ones(len(B)), np.log(B[:, 0])]))
        lam = float(-lb[1])
    samp = d.sample(min(1500, len(d)), random_state=0)
    return {"beta": float(r["b"][1]), "t": float(r["t"][1]), "p": p_one_sided(r["t"][1]), "r2": r["r2"], "n": r["n"],
            "r2_trade_only": ti["r2"], "lambda": lam, "n_buckets": len(betas),
            "pass": bool(r["b"][1] > 0 and r["r2"] > 0.30),
            "scatter": [[float(a), float(b)] for a, b in zip(samp["ofi"], samp["dp_ticks"])],
            "depth_beta": betas}
