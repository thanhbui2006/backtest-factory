"""Two-stage intraday discovery on the Test engine (Dev redesign, docs/dev-redesign-plan.md).

Candidate = entry block x params x regime gate x exit geometry. Every candidate runs through StrategyEngine with
whole micro contracts sized by $ risk at an ATR stop, a session flat window, tick rounding and per-contract fees:
exactly what the Test app runs, so an exported candidate reproduces to the cent.

Stage 1 (5m OHLC, in-sample only): reject a candidate with fewer than min_trades, ambiguous_pnl_low <= 0 (profit
that depends on guessing the order of high and low inside a bar) or Sharpe <= 0 at 2x costs. Score = robust Sharpe
(min of 2x-cost Sharpe and the median Sharpe of itself and its one-step neighbours). N_eff per family from the
eigenvalues of the daily P&L correlation matrix, (sum l)^2 / sum l^2.
Stage 2 (shortlist): greedy pick by score with pairwise daily P&L correlation <= max_corr; rerun with the 1m bar
magnifier (retention = net 1m / net 5m); prop simulation on the 1m equity: Eval pass rate and days, Funded 60-day
survival, under the pessimistic favourable-before-adverse order inside each bar.
"""
import itertools
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app.core import intraday_blocks as IB
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings

MICROS = {"MNQ": (2.0, 0.61), "MES": (5.0, 0.61), "NQ": (20.0, 1.89), "ES": (50.0, 1.89)}  # $/point, fee per side
EXITS = [(1.0, 1.5), (1.5, 2.0), (2.0, 0.0)]  # (stop x ATR(14), target in R; 0 = no target, block or flat exits)


def space(blocks=None, gates=("none", "rth", "high_vol")) -> List[Dict[str, Any]]:
    out = []
    for name in blocks or IB.BLOCKS:
        grid = IB.BLOCKS[name]["grid"]
        keys = list(grid)
        for vals in itertools.product(*(grid[k] for k in keys)):
            for g in gates:
                if g == "rth" and IB.BLOCKS[name].get("rth_only"):
                    continue  # the block only enters in RTH already: the gate would duplicate it
                for e, (sl, rr) in enumerate(EXITS):
                    out.append({"id": len(out), "block": name, "family": IB.BLOCKS[name]["family"],
                                "params": dict(zip(keys, vals)), "gate": g, "exit": e, "sl_atr": sl, "rr": rr})
    return out


def label(c) -> str:
    p = ",".join(f"{k}={v}" for k, v in c["params"].items())
    return f"{c['block']}({p}) | {c['gate']} | SL {c['sl_atr']}ATR" + (f" TP {c['rr']}R" if c["rr"] else "")


def settings(c, symbol="MNQ", risk=300.0, capital=50_000.0, cost_mult=1.0, magnifier=False) -> StrategySettings:
    pv, fee = MICROS[symbol]
    swing = IB.BLOCKS[c["block"]].get("swing", False)
    return StrategySettings(
        initial_capital=capital, order_size_type="risk_usd", order_size=risk, whole_contracts=True,
        direction="long_short", stop_basis="atr", stop_loss_pct=c["sl_atr"], take_profit_pct=c["sl_atr"] * c["rr"],
        point_value=pv, tick_size=0.25, commission_type="cash_per_contract", commission_value=fee * cost_mult,
        slippage_type="ticks", slippage_value=1.0 * cost_mult, flat_window="" if swing else "16:05-18:00",
        bar_magnifier=magnifier)


def _daily(res, df) -> pd.Series:
    eq = pd.Series(res["equity"], index=df["trade_day"].to_numpy())
    last = eq.groupby(level=0).last()
    return last.diff().fillna(last.iloc[0] - res["metrics"]["initial_capital"])


def _sr(d: pd.Series) -> Optional[float]:
    sd = d.std()
    return float(d.mean() / sd * math.sqrt(252)) if len(d) > 20 and sd > 0 else None


def run_one(df, c, symbol="MNQ", risk=300.0, cost_mult=1.0, intrabar=None) -> Dict[str, Any]:
    t = IB.target(c["block"], df, gate=c["gate"], **c["params"]).astype(float)
    res = StrategyEngine(settings(c, symbol, risk, cost_mult=cost_mult, magnifier=intrabar is not None)).run(df, t, intrabar)
    m = res["metrics"]
    d = _daily(res, df)
    return {"net": round(float(m["net_profit"]), 2), "trades": int(m["total_trades"] or 0), "sharpe": _sr(d),
            "ambiguous_low": m["fill_coverage"]["ambiguous_pnl_low"], "daily": d, "res": res}


def neighbours(cands) -> Dict[int, List[int]]:
    """Same block, gate and exit; params one grid step apart in exactly one key."""
    nb: Dict[int, List[int]] = {c["id"]: [] for c in cands}
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for c in cands:
        groups.setdefault((c["block"], c["gate"], c["exit"]), []).append(c)
    for g in groups.values():
        grid = IB.BLOCKS[g[0]["block"]]["grid"]
        idx = {c["id"]: [grid[k].index(v) for k, v in c["params"].items()] for c in g}
        for a in g:
            for b in g:
                diff = [abs(x - y) for x, y in zip(idx[a["id"]], idx[b["id"]])]
                if sum(diff) == 1:
                    nb[a["id"]].append(b["id"])
    return nb


def n_eff(daily: pd.DataFrame) -> float:
    if daily.shape[1] < 2:
        return float(daily.shape[1])
    corr = np.nan_to_num(np.corrcoef(daily.fillna(0.0).to_numpy().T))
    lam = np.clip(np.linalg.eigvalsh(corr), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum()) if (lam ** 2).sum() > 0 else 1.0


def stage1(df, cands, symbol="MNQ", risk=300.0, min_trades=100, progress=None) -> Dict[str, Any]:
    rows, daily = [], {}
    for k, c in enumerate(cands):
        a = run_one(df, c, symbol, risk)
        b = run_one(df, c, symbol, risk, cost_mult=2.0)
        daily[c["id"]] = a["daily"]
        rows.append({**c, "label": label(c), "net": a["net"], "trades": a["trades"], "sharpe": a["sharpe"],
                     "sharpe_2x": b["sharpe"], "net_2x": b["net"], "ambiguous_low": a["ambiguous_low"]})
        if progress:
            progress(k + 1, len(cands))
    by_id = {r["id"]: r for r in rows}
    nb = neighbours(cands)
    for r in rows:
        own = [r["sharpe"]] + [by_id[j]["sharpe"] for j in nb[r["id"]]]
        own = [x for x in own if x is not None]
        med = float(np.median(own)) if own else None
        r["robust_sharpe"] = None if r["sharpe_2x"] is None or med is None else round(min(r["sharpe_2x"], med), 3)
        why = []
        if r["trades"] < min_trades:
            why.append(f"< {min_trades} trades")
        if r["ambiguous_low"] is not None and r["ambiguous_low"] <= 0:
            why.append("loses if every ambiguous bar went against it")
        if not r["sharpe_2x"] or r["sharpe_2x"] <= 0:
            why.append("Sharpe <= 0 at 2x costs")
        r["rejected"] = why
    D = pd.DataFrame(daily).fillna(0.0)
    fams = {}
    for f in sorted({c["family"] for c in cands}):
        ids = [c["id"] for c in cands if c["family"] == f]
        fams[f] = {"variants": len(ids), "n_eff": round(n_eff(D[ids]), 2)}
    from backend.app.core.metrics import expected_max_normal
    n_tot = n_eff(D)
    years = max(len(D) / 252.0, 1e-9)
    noise = float(expected_max_normal(max(1.0, n_tot)) / math.sqrt(years))  # best annual Sharpe of N_eff no-skill tries
    for r in rows:
        r["beats_noise"] = r["robust_sharpe"] is not None and r["robust_sharpe"] > noise
    rows.sort(key=lambda r: (not r["rejected"], r["robust_sharpe"] if r["robust_sharpe"] is not None else -9), reverse=True)
    return {"rows": rows, "families": fams, "n_eff": round(n_tot, 2), "noise_sharpe": round(noise, 3), "survivors": sum(not r["rejected"] for r in rows), "daily": D}


def shortlist(s1, k=20, max_corr=0.7) -> List[int]:
    D, picked = s1["daily"], []
    for r in s1["rows"]:
        if r["rejected"] or len(picked) >= k:
            continue
        x = D[r["id"]]
        if all(abs(np.nan_to_num(np.corrcoef(x, D[j])[0, 1])) <= max_corr for j in picked):
            picked.append(r["id"])
    return picked


def stage2(df, intrabar, cands_by_id, ids, symbol="MNQ", risk=300.0, eval_plan="topstep_50k",
           funded_risk=150.0, n_sims=500) -> List[Dict[str, Any]]:
    from backend.app.core.prop_firm import PLANS, PropRules, days_from_equity, prop_firm_monte_carlo
    plan = PLANS[eval_plan]["rules"]
    out = []
    for i in ids:
        c = cands_by_id[i]
        base = run_one(df, c, symbol, risk)
        fine = run_one(df, c, symbol, risk, intrabar=intrabar)
        res = fine["res"]
        days = days_from_equity(df["trade_day"].tolist(), np.asarray(res["equity"]), np.asarray(res["equity_low"]),
                                res["metrics"]["initial_capital"], equity_high=np.asarray(res["equity_high"]))
        ev = prop_firm_monte_carlo(days, PropRules(**plan), n_sims=n_sims)["by_contracts"][0]
        funded = PropRules(**{**plan, "profit_target": 1e12, "max_days": 60, "consistency_pct": None, "min_days": 0})
        fund = prop_firm_monte_carlo(days, funded, contracts=(funded_risk / risk,), n_sims=n_sims)["by_contracts"][0]
        out.append({"id": i, "label": label(c), "net_5m": base["net"], "net_1m": fine["net"],
                    "retention": round(fine["net"] / base["net"], 3) if base["net"] > 0 else None,
                    "sharpe_1m": fine["sharpe"], "trades": fine["trades"],
                    "eval_pass_pct": ev["pass_pct"], "eval_days": ev["median_days_to_pass"],
                    "funded_60d_survival_pct": round(100.0 - fund["fail_pct"], 2)})
    return out


def gates(row: Dict[str, Any], mode: str = "funded") -> List[Dict[str, Any]]:
    """Stage-2 checks for the two account goals (brief G3/G6; Eval scored on pass rate x speed, Funded on survival)."""
    ret = row.get("retention")
    if mode == "eval":
        rules = [("1m magnifier keeps >= 75% of the 5m profit", ret is not None and ret >= 0.75),
                 ("Eval pass >= 50%", row["eval_pass_pct"] >= 50.0)]
    else:
        rules = [("1m magnifier keeps >= 85% of the 5m profit", ret is not None and ret >= 0.85),
                 ("Funded survives 60 days >= 85%", row["funded_60d_survival_pct"] >= 85.0)]
    return [{"name": n, "pass": bool(p)} for n, p in rules]


def export(c, symbol="MNQ", risk=300.0) -> Dict[str, Any]:
    """Test-app strategy code + Properties for a candidate. The code calls the same block, so Test reproduces Dev."""
    args = ", ".join(f"{k}={v!r}" for k, v in c["params"].items())
    tgt = f", target={c['sl_atr'] * c['rr']!r}" if c["rr"] else ""
    code = (f"from backend.app.core.intraday_blocks import target as _target\n\n\n"
            f"def generate_signals(df, {args}):\n"
            f"    # {label(c)}\n"
            f"    exits(stop={c['sl_atr']!r}{tgt}, basis=\"atr\")\n"
            f"    return _target({c['block']!r}, df, gate={c['gate']!r}, {', '.join(f'{k}={k}' for k in c['params'])})\n")
    s = settings(c, symbol, risk).to_dict()
    s.update(stop_loss_pct=0.0, take_profit_pct=0.0)  # exits() in the code carries them
    return {"code": code, "settings": s, "label": label(c)}
