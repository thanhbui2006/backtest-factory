"""Hybrid lab: combine the verified pieces and let out-of-sample statistics decide which combination is worth it.

Pieces (each tested against its source elsewhere):
  signal   MOP (2012) 12-month TSMOM sign; or the Hurst-Ooi-Pedersen (2017) equal blend of 1-, 3-, 12-month signs.
  risk     MOP EWMA volatility (centre of mass 60 days); or a Corsi (2009) HAR forecast of 5-minute realized
           volatility, in POINTS (exact on an additively back-adjusted series), direct 22-day-ahead regression,
           scaled to close-to-close variance (Hansen & Lunde 2005: c = sum dP^2 / sum RV^2 over a trailing window),
           because intraday RV misses the overnight move.
  combine  equal risk budget per instrument; or equal risk contribution (Maillard, Roncalli, Teiletche 2010) on
           the Ledoit-Wolf (2004, JMVA) shrunk covariance of the per-instrument strategy returns.
Everything is decided at month ends with data up to that close and held over the next month. Costs: commission
per side plus one tick of slippage per side on every contract traded, positions rounded to 0.1 contract
(micro contracts are 1/10 of the e-mini for ES, NQ, GC).

Vol forecasts are also compared directly with QLIKE (Patton 2011, robust to noise in the realized proxy) and a
Diebold-Mariano test with Newey-West variance, because sizing quality does not need a Sharpe ratio to be judged.
"""
import math
from itertools import product
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm

ANNUAL = 261
DELTA = 60.0 / 61.0


# ---------- covariance shrinkage ----------
def ledoit_wolf(x: np.ndarray):
    """Ledoit & Wolf (2004, JMVA 88) eq. (14): S* = (b^2/d^2) m I + (a^2/d^2) S, with ||A||^2 = tr(AA')/p,
    S = X'X/n on demeaned X, m = tr(S)/p, d^2 = ||S - mI||^2, b^2 = min(d^2, (1/n^2) sum_k ||x_k x_k' - S||^2),
    a^2 = d^2 - b^2. Returns (S*, shrinkage weight b^2/d^2)."""
    x = np.asarray(x, float)
    x = x - x.mean(axis=0)
    n, p = x.shape
    s = x.T @ x / n
    m = np.trace(s) / p
    d2 = np.sum((s - m * np.eye(p)) ** 2) / p
    if d2 <= 0:
        return s, 0.0
    bbar2 = sum(np.sum((np.outer(r, r) - s) ** 2) for r in x) / p / n ** 2
    b2 = min(bbar2, d2)
    a2 = d2 - b2
    return (b2 / d2) * m * np.eye(p) + (a2 / d2) * s, float(b2 / d2)


def erc(cov: np.ndarray, iters: int = 2000) -> np.ndarray:
    n = len(cov); w = np.ones(n) / n
    for _ in range(iters):
        prev = w.copy()
        for i in range(n):
            c = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-c + math.sqrt(c * c + 4 * cov[i, i] / n)) / (2 * cov[i, i])
        if np.abs(w - prev).max() < 1e-13:
            break
    return w / w.sum()


# ---------- volatility forecasts (annualised, in points) ----------
def ewma_vol(dp: pd.Series) -> pd.Series:
    """MOP eq. (1) on point changes; value at t uses changes through t."""
    ew = dict(alpha=1 - DELTA, adjust=True)
    return np.sqrt(((dp ** 2).ewm(**ew).mean() - dp.ewm(**ew).mean() ** 2).clip(lower=0) * ANNUAL)


def har_vol(rv: pd.Series, dp: pd.Series, decide: pd.Series, horizon: int = 22, scale_window: int = 500,
            min_obs: int = 250) -> pd.Series:
    """At each decision day t: fit RV_avg(t+1..t+h) = c + b_d RV_t + b_w RV^(w)_t + b_m RV^(m)_t by OLS on rows whose
    target window ends on or before t (no look-ahead), forecast from row t, then scale to close-to-close variance."""
    X = pd.DataFrame({"d": rv, "w": rv.rolling(5).mean(), "m": rv.rolling(22).mean()})
    y = rv[::-1].rolling(horizon).mean()[::-1].shift(-1)            # mean of rv[t+1 .. t+h]
    ratio_num = (dp ** 2).rolling(scale_window, min_periods=min_obs).sum()
    ratio_den = (rv ** 2).rolling(scale_window, min_periods=min_obs).sum()
    out = pd.Series(np.nan, index=rv.index)
    pos = {d: i for i, d in enumerate(rv.index)}
    A_all = np.column_stack([np.ones(len(X)), X.to_numpy()])
    yv = y.to_numpy()
    for d in rv.index[decide.reindex(rv.index, fill_value=False).to_numpy()]:
        i = pos[d]
        last = i - horizon                                          # target rv[j+1..j+h] known iff j + h <= i
        if last < min_obs:
            continue
        A = A_all[:last + 1]; t = yv[:last + 1]
        ok = np.isfinite(A).all(axis=1) & np.isfinite(t)
        if ok.sum() < min_obs or not np.isfinite(A_all[i]).all():
            continue
        coef, *_ = np.linalg.lstsq(A[ok], t[ok], rcond=None)
        f = float(A_all[i] @ coef)
        c = ratio_num.iloc[i] / ratio_den.iloc[i] if ratio_den.iloc[i] > 0 else np.nan
        if f > 0 and np.isfinite(c):
            out.iloc[i] = f * math.sqrt(c) * math.sqrt(ANNUAL)
    return out


def qlike(real_var: np.ndarray, fc_var: np.ndarray) -> np.ndarray:
    """Patton (2011) QLIKE loss, normalised to 0 at a perfect forecast."""
    r = real_var / fc_var
    return r - np.log(r) - 1


def diebold_mariano(l1: np.ndarray, l2: np.ndarray, lags: int) -> Dict[str, float]:
    """DM test on d = l1 - l2 with a Newey-West (Bartlett) long-run variance; d < 0 means forecast 1 is better."""
    d = np.asarray(l1) - np.asarray(l2)
    d = d[np.isfinite(d)]
    n = len(d); dm = d - d.mean()
    lrv = dm @ dm / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (dm[k:] @ dm[:-k]) / n
    t = d.mean() / math.sqrt(lrv / n) if lrv > 0 else 0.0
    return {"mean_diff": float(d.mean()), "t": float(t), "p": float(2 * norm.sf(abs(t))), "n": int(n)}


# ---------- strategy ----------
def month_ends(idx: pd.DatetimeIndex) -> pd.Series:
    s = idx.to_series()
    return s.groupby(idx.to_period("M")).transform("max") == s


def signals(close: pd.Series, kind: str) -> pd.Series:
    if kind == "mop12":
        return np.sign(close - close.shift(252))
    return (np.sign(close - close.shift(21)) + np.sign(close - close.shift(63)) + np.sign(close - close.shift(252))) / 3


def run_grid(assets: Dict[str, Dict[str, Any]], capital: float = 1_000_000, target_vol: float = 0.10,
             commission: float = 2.5, cov_window: int = 252, combos=None) -> Dict[str, Any]:
    """assets: symbol -> {close (daily, adjusted), rv (daily points RV), point_value, tick}. Returns per-variant daily
    PnL (after costs) and the statistics, plus the vol-forecast contest."""
    idx = None
    for a in assets.values():
        i = a["close"].dropna().index
        idx = i if idx is None else idx.intersection(i)
    idx = idx.sort_values()
    me = month_ends(idx)
    dp = {k: a["close"].reindex(idx).diff() for k, a in assets.items()}
    vols = {"ewma": {k: ewma_vol(dp[k]) for k in assets},
            "har": {k: har_vol(assets[k]["rv"].reindex(idx), dp[k], me) for k in assets}}
    vols["max"] = {k: np.maximum(vols["ewma"][k], vols["har"][k]) for k in assets}   # NaN where HAR is missing
    sigs = {s: {k: signals(assets[k]["close"].reindex(idx), s) for k in assets} for s in ("mop12", "blend")}

    variants, pnls = [], {}
    for s, v, c in (combos or product(("mop12", "blend"), ("ewma", "har"), ("equal", "erc_lw"))):
        name = f"{s}|{v}|{c}"
        decide = me.copy()
        for k in assets:
            decide &= sigs[s][k].notna() & vols[v][k].gt(0) & vols["har"][k].reindex(idx).notna().cummax()
        # unit strategy per asset: signal * 1/sigma (one unit of annual vol in $ = 1 per $1 of target)
        unit = {k: (sigs[s][k] / (vols[v][k] * assets[k]["point_value"])).where(decide) for k in assets}
        unit_ret = pd.DataFrame({k: unit[k].ffill().shift(1) * dp[k] * assets[k]["point_value"] for k in assets})
        contracts = pd.DataFrame(index=idx, columns=list(assets), dtype=float)
        for d in idx[decide.to_numpy()]:
            i = idx.get_loc(d)
            if c == "equal":
                w = np.ones(len(assets)) / len(assets)
                hist = unit_ret.iloc[max(0, i - cov_window + 1):i + 1].dropna()
            else:
                hist = unit_ret.iloc[max(0, i - cov_window + 1):i + 1].dropna()
                if len(hist) < 60:
                    continue
                cov, _ = ledoit_wolf(hist.to_numpy())
                w = erc(cov)
            if len(hist) >= 60:                                     # scale the mix to target vol (LW covariance)
                cov, _ = ledoit_wolf(hist.to_numpy())
                port = math.sqrt(max(w @ cov @ w * ANNUAL, 1e-18))
                k_scale = target_vol * capital / port
            else:
                k_scale = target_vol * capital * len(assets) ** -0.5   # each unit is 1 vol unit, assume independent
            for j, k in enumerate(assets):
                contracts.loc[d, k] = round(float(w[j] * k_scale * unit[k].loc[d]) * 10) / 10
        contracts = contracts.ffill().fillna(0.0)
        held = contracts.shift(1).fillna(0.0)
        gross = sum(held[k] * dp[k] * assets[k]["point_value"] for k in assets)
        traded = contracts.diff().abs().fillna(contracts.abs())
        cost = sum(traded[k] * (commission + assets[k]["tick"] * assets[k]["point_value"]) for k in assets)
        net = (gross - cost).fillna(0.0)
        start = contracts.abs().sum(axis=1).gt(0).idxmax()
        net = net.loc[start:]
        pnls[name] = net
        variants.append({"name": name, "signal": s, "vol": v, "combine": c,
                         "turnover_contracts_per_year": float(traded.loc[start:].sum().sum() / (len(net) / ANNUAL)),
                         "cost_per_year": float(cost.loc[start:].sum() / (len(net) / ANNUAL)),
                         "last_contracts": {k: float(contracts[k].iloc[-1]) for k in assets}})
    common = max(p.index[0] for p in pnls.values())            # same window for every variant (fair PBO / DSR)
    pnls = {k: p.loc[common:] for k, p in pnls.items()}
    return {"pnl": pnls, "variants": variants, "vols": vols, "dp": dp, "index": idx}


def vol_contest(vols: Dict[str, Dict[str, pd.Series]], dp: Dict[str, pd.Series], horizon: int = 22) -> List[Dict[str, Any]]:
    """Realized = annualised mean of dP^2 over the next `horizon` days; compare the forecasts made at decision days."""
    rows = []
    for k in dp:
        real = (dp[k] ** 2)[::-1].rolling(horizon).mean()[::-1].shift(-1) * ANNUAL
        h = vols["har"][k]
        e = vols["ewma"][k].where(h.notna())
        df = pd.DataFrame({"real": real, "har": h ** 2, "ewma": e ** 2}).dropna()
        df = df[df["real"] > 0]
        lh, le = qlike(df["real"].to_numpy(), df["har"].to_numpy()), qlike(df["real"].to_numpy(), df["ewma"].to_numpy())
        dm = diebold_mariano(lh, le, lags=1)          # decision days are a month apart: windows do not overlap
        rows.append({"symbol": k, "n": int(len(df)), "qlike_har": float(lh.mean()), "qlike_ewma": float(le.mean()),
                     "dm_t": dm["t"], "dm_p": dm["p"],
                     "ratio_real_to_har": float(np.median(np.sqrt(df["real"] / df["har"]))),
                     "ratio_real_to_ewma": float(np.median(np.sqrt(df["real"] / df["ewma"])))})
    return rows


def load_assets(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    """Daily session closes and 5-minute realized volatility in points, per CME trade day."""
    from backend.app.data.loader import list_data_files, load_dataset
    from backend.app.data.instruments import get_instrument
    files = {f["instrument"]: f["filename"] for f in reversed(list_data_files())
             if f["filename"].startswith("market/futures_1m/")}
    out = {}
    for s in symbols:
        fn = files[s]; inst = get_instrument(s)
        daily = load_dataset(fn, "1D").set_index("dt")["close"]
        m5 = load_dataset(fn, "5m")
        dpts = m5.groupby("trade_day")["close"].diff()
        rv = np.sqrt((dpts ** 2).groupby(m5["trade_day"]).sum())
        rv.index = pd.to_datetime(rv.index.astype(str), format="%Y%m%d")
        out[s] = {"close": daily, "rv": rv.reindex(daily.index), "point_value": inst["point_value"], "tick": inst["tick_size"]}
    return out


def summarize(grid: Dict[str, Any], capital: float, target_vol: float) -> Dict[str, Any]:
    from backend.app.core.metrics import deflated_sharpe, pbo_cscv
    names = list(grid["pnl"])
    M = pd.DataFrame(grid["pnl"]).fillna(0.0)
    x = M.to_numpy() / capital
    sr = x.mean(0) / x.std(0, ddof=1)
    rows = []
    for j, v in enumerate(grid["variants"]):
        r = x[:, j]; z = (r - r.mean()) / r.std()
        eq = M.iloc[:, j].cumsum()
        rows.append({**v, "sharpe": float(sr[j] * math.sqrt(ANNUAL)), "ann_vol": float(r.std(ddof=1) * math.sqrt(ANNUAL)),
                     "vol_hit": float(r.std(ddof=1) * math.sqrt(ANNUAL) / target_vol),
                     "ann_ret": float(r.mean() * ANNUAL), "max_dd": float((eq - eq.cummax()).min() / capital),
                     "psr0": float(deflated_sharpe(sr[j], [], len(r), float(np.mean(z ** 3)), float(np.mean(z ** 4)), sr0=0.0)),
                     "skew": float(np.mean(z ** 3)), "kurt": float(np.mean(z ** 4))})
    best = int(np.argmax(sr))
    zb = (x[:, best] - x[:, best].mean()) / x[:, best].std()
    dsr = deflated_sharpe(sr[best], list(sr), len(x), float(np.mean(zb ** 3)), float(np.mean(zb ** 4)))
    pbo = pbo_cscv(x, s=16)
    corr = np.corrcoef(x.T)
    step = max(1, len(M) // 700)
    eq = {n: [round(float(v) / capital, 5) for v in M[n].cumsum().iloc[::step]] for n in names}
    return {"start": str(M.index[0].date()), "end": str(M.index[-1].date()), "days": int(len(M)),
            "dates": [str(d.date()) for d in M.index[::step]], "equity": eq, "variants": rows,
            "best": names[best], "dsr_best": dsr, "pbo": pbo, "corr": corr.round(3).tolist(), "names": names}
