"""Prop-firm evaluation Monte Carlo.

Whole trading days are bootstrapped from the backtest, keeping each day's trade sequence and
intraday excursions (trade MAE), then run through the evaluation rules. Defaults are the Apex
50K end-of-day account: +3,000 target, 2,000 EOD trailing drawdown, 1,000
daily loss limit.
"""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Day = List[Tuple[float, ...]]  # [(pnl, mae <= 0[, mfe >= 0]), ...] per step, in time order


@dataclass
class PropRules:
    start_balance: float = 50_000.0
    profit_target: float = 3_000.0
    max_drawdown: float = 2_000.0
    daily_loss_limit: Optional[float] = 1_000.0  # None = no limit
    max_days: int = 60  # sessions simulated before giving up ("timeout")
    trail_stop_offset: Optional[float] = None  # threshold stops rising at start + offset (0 = locks at the start balance)
    drawdown_type: str = "eod"  # eod: trails end-of-day balances | intraday: trails the real-time peak incl. open P&L | static
    dll_fails: bool = False  # True: touching the daily loss limit fails the account; False: it only ends the day
    consistency_pct: Optional[float] = None  # best day must be <= this % of total profit to pass (e.g. 50)
    min_days: int = 0  # trading days (days with any P&L) needed before a pass counts


def simulate_account(days: Sequence[Day], rules: PropRules) -> Dict[str, Any]:
    """Walk the sessions step by step. Inside a step the favourable excursion is assumed to come before the adverse one,
    the pessimistic order for intraday trailing (the threshold rises first, then the dip is tested against it)."""
    start = rules.start_balance
    balance = start
    lock = None if rules.trail_stop_offset is None else start + rules.trail_stop_offset
    capped = lambda t: t if lock is None else min(t, lock)
    threshold = start - rules.max_drawdown
    peak = balance
    target = start + rules.profit_target
    best_day = 0.0
    traded = 0
    dll = rules.daily_loss_limit
    for n, steps in enumerate(days[: rules.max_days], start=1):
        day_pnl = 0.0
        active = any(st[0] != 0 or st[1] != 0 for st in steps)
        traded += active
        for st in steps:
            pnl, mae = st[0], min(st[1], 0.0)
            mfe = max(st[2], 0.0) if len(st) > 2 else max(pnl, 0.0)
            if rules.drawdown_type == "intraday":
                peak = max(peak, balance + mfe)
                threshold = max(threshold, capped(peak - rules.max_drawdown))
            hit_dll = dll is not None and day_pnl + mae <= -dll
            if hit_dll:
                pnl = mae = max(-dll - day_pnl, mae)  # the firm flattens at the limit
            if balance + mae <= threshold:
                return {"result": "fail", "days": n, "balance": balance + mae}
            if hit_dll and rules.dll_fails:
                return {"result": "fail", "days": n, "balance": balance + pnl}
            balance += pnl
            day_pnl += pnl
            if rules.drawdown_type == "intraday":
                peak = max(peak, balance)
                threshold = max(threshold, capped(peak - rules.max_drawdown))
            if balance <= threshold:
                return {"result": "fail", "days": n, "balance": balance}
            profit = balance - start
            if (balance >= target and traded >= rules.min_days and
                    (rules.consistency_pct is None or max(best_day, day_pnl) <= rules.consistency_pct / 100.0 * profit)):
                return {"result": "pass", "days": n, "balance": balance}
            if hit_dll:
                break
        best_day = max(best_day, day_pnl)
        if rules.drawdown_type == "eod":
            peak = max(peak, balance)
            threshold = max(threshold, capped(peak - rules.max_drawdown))
    if len(days) >= rules.max_days:
        return {"result": "timeout", "days": rules.max_days, "balance": balance}
    return {"result": "open", "days": len(days), "balance": balance}


def days_from_equity(session_dates: Sequence[str], equity: np.ndarray, equity_low: np.ndarray,
                     start: float, scale: float = 1.0, equity_high: Optional[np.ndarray] = None) -> List[Day]:
    """One (pnl, worst excursion) step per bar, grouped by trading session. Built from mark-to-market
    equity, so positions held overnight count against each day they are open, at bar resolution."""
    prev = np.concatenate(([start], equity[:-1]))
    pnl = (equity - prev) * scale
    dip = np.minimum(equity_low - prev, 0.0) * scale
    top = np.maximum((equity if equity_high is None else equity_high) - prev, 0.0) * scale
    days: List[Day] = []
    last = None
    for d, p, m, u in zip(session_dates, pnl, dip, top):
        if d != last:
            days.append([])
            last = d
        days[-1].append((float(p), float(m), float(u)))
    return days


def haircut_days(days: List[Day], k: float) -> List[Day]:
    """Keep share k of the total profit: the rest comes off evenly across days that traded, and inside a day across
    its steps, with excursions moved by the same amount. Flat days stay flat. No profit: nothing to take off."""
    total = sum(st[0] for day in days for st in day)
    active = [any(st[0] != 0 or st[1] != 0 for st in day) for day in days]
    if k >= 1.0 or total <= 0 or not any(active):
        return days
    per_day = total * (1.0 - k) / sum(active)
    out = []
    for day, on in zip(days, active):
        d = per_day / len(day) if on else 0.0
        out.append([tuple(x - d for x in st) for st in day] if on else day)
    return out


def _block(daily):
    from backend.app.core.timeseries import optimal_block
    return optimal_block(daily)


def day_block_paths(daily: np.ndarray, sims: int, length: int, seed: int) -> np.ndarray:
    """sims x length session indices by stationary bootstrap (Politis & Romano 1994): blocks start at random sessions,
    have geometric lengths with the Politis-White mean (optimal_block of the daily P&L) and wrap around. Independent
    draws (block 1) would break the losing streaks that trigger trailing drawdowns."""
    from backend.app.core.timeseries import optimal_block
    rng = np.random.default_rng(seed)
    t = len(daily)
    block = optimal_block(daily)
    new = rng.random((sims, length)) < 1.0 / block
    new[:, 0] = True
    starts = rng.integers(0, t, size=(sims, length))
    pos = np.arange(length)
    seg = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return (np.take_along_axis(starts, seg, axis=1) + (pos - seg)) % t


try:
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None

_KIND = {"eod": 0, "intraday": 1, "static": 2}


def _sim_core(order, off, pnl, mae, mfe, act, start, max_dd, target, dll, has_dll, dll_fails, lock, has_lock,
              cons, has_cons, min_days, max_days, kind):
    """simulate_account on flat arrays, same operations in the same order. Returns (code, days, balance):
    code 0 fail, 1 pass, 2 timeout, 3 open."""
    balance = start
    threshold = start - max_dd
    peak = balance
    tgt = start + target
    best_day = 0.0
    traded = 0
    nd = min(len(order), max_days)
    for n in range(nd):
        d = order[n]
        day_pnl = 0.0
        traded += act[d]
        for k in range(off[d], off[d + 1]):
            p, m, u = pnl[k], min(mae[k], 0.0), max(mfe[k], 0.0)
            if kind == 1:
                if balance + u > peak:
                    peak = balance + u
                t = peak - max_dd
                if has_lock and lock < t:
                    t = lock
                if t > threshold:
                    threshold = t
            hit = has_dll and day_pnl + m <= -dll
            if hit:
                v = -dll - day_pnl
                if m > v:
                    v = m
                p = v
                m = v
            if balance + m <= threshold:
                return 0, n + 1, balance + m
            if hit and dll_fails:
                return 0, n + 1, balance + p
            balance += p
            day_pnl += p
            if kind == 1:
                if balance > peak:
                    peak = balance
                t = peak - max_dd
                if has_lock and lock < t:
                    t = lock
                if t > threshold:
                    threshold = t
            if balance <= threshold:
                return 0, n + 1, balance
            profit = balance - start
            bd = best_day if best_day > day_pnl else day_pnl
            if balance >= tgt and traded >= min_days and ((not has_cons) or bd <= cons / 100.0 * profit):
                return 1, n + 1, balance
            if hit:
                break
        if day_pnl > best_day:
            best_day = day_pnl
        if kind == 0:
            if balance > peak:
                peak = balance
            t = peak - max_dd
            if has_lock and lock < t:
                t = lock
            if t > threshold:
                threshold = t
    if len(order) >= max_days:
        return 2, max_days, balance
    return 3, len(order), balance


if njit is not None:
    _sim_core = njit(cache=True)(_sim_core)


def _flat(days: List[Day], size: float):
    off = np.zeros(len(days) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(d) for d in days])
    a = np.array([st[:2] + ((st[2],) if len(st) > 2 else (max(st[0], 0.0),)) for d in days for st in d] or [(0, 0, 0)],
                 dtype=float) * size
    act = np.array([int(any(st[0] != 0 or st[1] != 0 for st in d)) for d in days], dtype=np.int64)
    return off, a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy(), act


def _sim_fast(flat, path, r: "PropRules"):
    off, p, m, u, act = flat
    code, n, bal = _sim_core(np.asarray(path, dtype=np.int64), off, p, m, u, act, float(r.start_balance),
                             float(r.max_drawdown), float(r.profit_target), float(r.daily_loss_limit or 0.0),
                             r.daily_loss_limit is not None, bool(r.dll_fails),
                             float(r.start_balance + (r.trail_stop_offset or 0.0)), r.trail_stop_offset is not None,
                             float(r.consistency_pct or 0.0), r.consistency_pct is not None, int(r.min_days),
                             int(r.max_days), _KIND[r.drawdown_type])
    return {"result": ("fail", "pass", "timeout", "open")[code], "days": int(n), "balance": float(bal)}



def compress_days(days: List[Day]) -> List[Day]:
    """Drop steps with no P&L and no excursion (flat bars). They change no balance, peak or threshold and cannot
    pass the account, so simulate_account gives the same result; a 1m day shrinks from ~1,380 steps to the bars
    actually in a position."""
    return [[st for st in day if any(v != 0 for v in st)] for day in days]


def prop_firm_monte_carlo(days: List[Day], rules: PropRules, contracts: Sequence[float] = (1.0,),
                          n_sims: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """days: per-contract daily paths from days_from_equity. Each size multiplies them
    (0.1 = one micro when the backtest traded minis). Flat sessions stay in, so time-to-pass is realistic."""
    if not days:
        raise ValueError("No sessions to simulate")
    pool = compress_days(days)
    daily = np.array([sum(st[0] for st in day) for day in days])
    picks = day_block_paths(daily, n_sims, rules.max_days, seed)
    rows = []
    for size in contracts:
        flat = _flat(pool, size)
        outcomes = [_sim_fast(flat, path, rules) for path in picks]
        results = np.array([o["result"] for o in outcomes])
        pass_days = [o["days"] for o in outcomes if o["result"] == "pass"]
        rows.append({
            "contracts": size,
            "pass_pct": round(float(np.mean(results == "pass") * 100), 2),
            "fail_pct": round(float(np.mean(results == "fail") * 100), 2),
            "timeout_pct": round(float(np.mean(results == "timeout") * 100), 2),
            "median_days_to_pass": float(np.median(pass_days)) if pass_days else None,
            "mean_attempt_days": round(float(np.mean([o["days"] for o in outcomes])), 2),
            # a subscription is paid once per started 21 sessions of each attempt
            "mean_attempt_months": round(float(np.mean([math.ceil(o["days"] / 21) for o in outcomes])), 3),
        })
        p = rows[-1]["pass_pct"] / 100.0
        rows[-1]["pass_se_pct"] = round(100.0 * math.sqrt(p * (1.0 - p) / n_sims), 2)  # sampling error of the simulation
    best = max(rows, key=lambda r: r["pass_pct"])
    active = sum(any(st[0] != 0 or st[1] != 0 for st in day) for day in days)
    # Days are drawn in blocks (stationary bootstrap, Politis-White length), so streaks of losing days survive.
    r1 = float(np.corrcoef(daily[1:], daily[:-1])[0, 1]) if len(daily) > 2 and daily.std() > 0 else 0.0
    return {"rules": rules.__dict__, "n_sims": n_sims, "seed": seed, "trading_days": len(days),
            "days_with_trades": active, "by_contracts": rows, "best_contracts": best["contracts"],
            "day_autocorr": round(r1, 3), "day_autocorr_significant": bool(abs(r1) > 2.0 / math.sqrt(len(daily))),
            "block_days": round(_block(daily), 2)}


# ---------------------------------------------------------------- plan presets for the prop scan
# Evaluation rules as published (checked 2026-10-20; full table with sources: docs/research/reports/Futures prop firm rules 2026.md).
# Where official pages disagree the stricter value is used. Breaches are tested against intrabar equity.
# Firms change rules and prices often: verify on the firm's site before buying. fee = evaluation price in USD
# (monthly for subscriptions, one-time otherwise); None = no reliable current price. max_days counts trading sessions.
def _plan(firm, name, size, target, dd, *, kind="eod", dll=None, dll_fails=False, lock=None, consistency=None,
          min_days=0, max_days=60, fee=None, fee_note="", max_contracts=None, source="", confidence="official"):
    return {"firm": firm, "name": f"{firm} {name} {size // 1000}K", "size": size, "fee": fee, "fee_note": fee_note,
            "max_contracts": max_contracts, "source": source, "confidence": confidence,
            "rules": dict(start_balance=float(size), profit_target=float(target), max_drawdown=float(dd),
                          daily_loss_limit=dll, dll_fails=dll_fails, drawdown_type=kind, trail_stop_offset=lock,
                          consistency_pct=consistency, min_days=min_days, max_days=max_days)}


_TOPSTEP = "https://help.topstep.com/en/articles/8284204-what-is-the-maximum-loss-limit"
_APEX = "https://support.apextraderfunding.com/hc/en-us"
_MFFU = "https://help.myfundedfutures.com/"
_FTMO = "https://promo.ftmo.com/introducing-futures/"
PLANS = {}
for size, t, dd, dll, fee, mx in ((50_000, 3000, 2000, 1000, 49, 5), (100_000, 6000, 3000, 2000, 99, 10),
                                  (150_000, 9000, 4500, 3000, 199, 15)):
    PLANS[f"topstep_{size // 1000}k"] = _plan("Topstep", "Combine", size, t, dd, dll=dll, lock=0, consistency=55,
                                              fee=fee, fee_note="per month + $149 activation (standard path)",
                                              max_contracts=mx, source=_TOPSTEP)
for size, t, dd, dll in ((25_000, 1500, 1000, 500), (50_000, 3000, 2000, 1000), (100_000, 6000, 3000, 1500),
                         (150_000, 9000, 4000, 2000)):
    # 30 calendar days from purchase ~ 21 sessions; prices change with near-constant coupons, so none is set
    PLANS[f"apex_eod_{size // 1000}k"] = _plan("Apex", "EOD", size, t, dd, dll=dll, max_days=21, source=_APEX,
                                               confidence="official excerpts (help center blocked)")
    PLANS[f"apex_intraday_{size // 1000}k"] = _plan("Apex", "Intraday", size, t, dd, kind="intraday", max_days=21,
                                                    source=_APEX, confidence="official excerpts (help center blocked)")
for size, t, dd, rapid, pro, builder, bdll in ((25_000, 1500, 1000, 109, None, 105, 600),
                                               (50_000, 3000, 2000, 157, 227, 153, 1000),
                                               (100_000, 6000, 3000, 267, 344, None, 1750),
                                               (150_000, 9000, 4500, 347, 477, None, 2500)):
    k = size // 1000
    common = dict(lock=100, source=_MFFU, fee_note="one-time, $0 activation (Aug 2026 price snapshot)")
    PLANS[f"mffu_rapid_{k}k"] = _plan("MFFU", "Rapid", size, t, dd, consistency=50, min_days=2, fee=rapid, **common)
    PLANS[f"mffu_rapideod_{k}k"] = _plan("MFFU", "Rapid EOD", size, t, dd, consistency=30, min_days=4, **common)
    if pro:
        PLANS[f"mffu_pro_{k}k"] = _plan("MFFU", "Pro", size, t, dd, consistency=50, min_days=2, fee=pro, **common)
    PLANS[f"mffu_builder_{k}k"] = _plan("MFFU", "Builder", size, t, dd, dll=bdll, min_days=1, fee=builder, **common)
for size, t, gdd, gfee, pdd, pdll, pfee in ((50_000, 3000, 2000, 119, 3000, 1000, 139),
                                            (100_000, 6000, 3500, 169, 4500, 1500, 199),
                                            (150_000, 9000, 5000, 229, 6000, 2000, 269)):
    k = size // 1000
    PLANS[f"ftmo_growth_{k}k"] = _plan("FTMO", "Growth", size, t, gdd, lock=0, consistency=40, fee=gfee,
                                       fee_note="per month", source=_FTMO)
    PLANS[f"ftmo_pro_{k}k"] = _plan("FTMO", "Pro", size, t, pdd, lock=0, dll=pdll, dll_fails=True, consistency=50,
                                    fee=pfee, fee_note="per month", source=_FTMO, confidence="third-party")

_LUCID = "https://support.lucidtrading.com/"
_TRADEIFY = "https://intercom.help/tradeify/en/"
for size, t, dd in ((25_000, 1250, 1000), (50_000, 3000, 2000), (100_000, 6000, 3000), (150_000, 9000, 4500)):
    k = size // 1000
    # Daily loss limit is an optional checkout add-on at Lucid (off here); rules rolled out ~2026-10-19
    lucid = dict(lock=100, source=_LUCID, fee_note="one-time (price not verified)")
    PLANS[f"lucid_flex_{k}k"] = _plan("Lucid", "Flex", size, t, dd, consistency=40, **lucid)
    PLANS[f"lucid_pro_{k}k"] = _plan("Lucid", "Pro", size, t, dd, min_days=1, **lucid)
    PLANS[f"lucid_daily_{k}k"] = _plan("Lucid", "Daily", size, t, dd, consistency=40, min_days=2,  # stricter of 40/50
                                       confidence="official pages disagree (40 or 50%)", **lucid)
for size, t, sdd, sfee, gdd, gdll, gfee in ((25_000, 1500, 1000, 109, 1000, 600, 99),
                                           (50_000, 3000, 2000, 165, 2000, 1250, 145),
                                           (100_000, 6000, 3000, 265, 3500, 2500, 255),
                                           (150_000, 9000, 4500, 369, 5000, 3750, 369)):
    k = size // 1000
    # Tradeify's evaluation floor trails end-of-day and never locks during the evaluation
    PLANS[f"tradeify_select_{k}k"] = _plan("Tradeify", "Select", size, t, sdd, consistency=40, min_days=3, fee=sfee,
                                           fee_note="one-time, no activation fee", source=_TRADEIFY)
    PLANS[f"tradeify_growth_{k}k"] = _plan("Tradeify", "Growth", size, t, gdd, dll=gdll, min_days=1, fee=gfee,
                                           fee_note="one-time, no activation fee", source=_TRADEIFY)


def prop_scan(days: List[Day], plan_ids: Sequence[str], contracts: Sequence[float], n_sims: int = 1000,
              seed: int = 42) -> Dict[str, Any]:
    """Every plan x size on the same bootstrapped session paths (same seed), ranked by pass rate.
    cost_per_pass = fee x months per attempt / pass rate: average evaluation fees paid per funded account
    (a monthly fee counts once per started 21 sessions of the average attempt; activation fees not included)."""
    unknown = [p for p in plan_ids if p not in PLANS]
    if unknown or not plan_ids:
        raise ValueError(f"Unknown plans {unknown}; choose from {list(PLANS)}")
    rows = []
    for pid in plan_ids:
        plan = PLANS[pid]
        rules = PropRules(**plan["rules"])
        mc = prop_firm_monte_carlo(days, rules, contracts=contracts, n_sims=n_sims, seed=seed)
        for r in mc["by_contracts"]:
            over = plan["max_contracts"] is not None and r["contracts"] > plan["max_contracts"]
            fee = plan["fee"]
            # a subscription is paid every 21 sessions (about a month) an attempt stays open
            months = r["mean_attempt_months"] if "per month" in plan["fee_note"] else 1
            rows.append({"plan": pid, "name": plan["name"], **r, "fee": fee, "fee_note": plan["fee_note"],
                         "over_max_contracts": over, "confidence": plan["confidence"],
                         "cost_per_pass": round(fee * months / (r["pass_pct"] / 100.0), 2) if fee and r["pass_pct"] > 0 else None})
    rows.sort(key=lambda r: (not r["over_max_contracts"], r["pass_pct"]), reverse=True)
    return {"n_sims": n_sims, "seed": seed, "trading_days": len(days), "rows": rows,
            "checked": "2026-10-20", "day_autocorr": mc["day_autocorr"],
            "day_autocorr_significant": mc["day_autocorr_significant"]}
