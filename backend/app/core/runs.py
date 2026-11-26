"""Run provenance and run-to-run comparison.

Every backtest is stored with the exact inputs that produced it. The run id is a hash of those
inputs, so identical inputs always map to the same id (and must reproduce the same numbers).
Comparison reports which input groups changed: a difference is only attributable to the change
when exactly one group differs (code, data, or settings).
"""
import threading
import hashlib
from pathlib import Path
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from backend.app.core.metrics import extremes_index

from backend.app.data.loader import DATA_DIR, resolve_dataset

RUNS_DIR = os.path.join(DATA_DIR, "runs")
_SAVE_LOCK = threading.Lock()
_CORE = os.path.dirname(os.path.abspath(__file__))
VERSIONED_SOURCES = [os.path.join(_CORE, f) for f in ("strategy_engine.py", "fastpath.py", "strategy_runner.py",
                                                      "operators.py", "metrics.py", "monte_carlo.py",
                                                      "optimizer.py", "prop_firm.py")] + [
    os.path.join(_CORE, "..", "data", f) for f in ("loader.py", "instruments.py")]
# Any change to the engine or data code changes the version, so "identical inputs" is never a false claim.
ENGINE_VERSION = hashlib.sha256(b"".join(Path(f).read_bytes() for f in VERSIONED_SOURCES)).hexdigest()[:12]
COMPARE_METRICS = ("net_profit", "total_return_pct", "max_drawdown", "max_drawdown_pct", "sharpe_ratio",
                   "sortino_ratio", "psr_pct", "profit_factor", "total_trades", "win_rate_pct",
                   "avg_trade", "avg_trade_per_contract", "ratio_avg_win_loss", "commission_paid")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def provenance(code: str, dataset: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    path = resolve_dataset(dataset["filename"])
    stat = os.stat(path)
    inputs = {
        "code_sha256": _sha(code),
        "data": dict(dataset, file_bytes=stat.st_size, file_mtime=int(stat.st_mtime)),
        "settings": settings,
        "engine_version": ENGINE_VERSION,
    }
    inputs["run_id"] = _sha(json.dumps(inputs, sort_keys=True, default=str))[:12]
    return inputs


def params_label(params: Dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())[:80]


def save_run(prov: Dict[str, Any], code: str, label: str, metrics: Dict[str, Any], quality: Dict[str, Any],
             warnings: List[str], equity: np.ndarray, times: np.ndarray, trades: List[Dict[str, Any]],
             parameters: Optional[Dict[str, Any]] = None, daily: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    os.makedirs(RUNS_DIR, exist_ok=True)
    idx = extremes_index(np.asarray(equity, dtype=float), buckets=400)  # <= 2000 real bars, extremes kept
    record = {
        **prov,
        "label": label or params_label(parameters or {}) or f"run {prov['run_id'][:6]}",
        "parameters": parameters or {},
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code": code,
        "data_quality": quality,
        "warnings": warnings,
        "metrics": {k: v for k, v in metrics.items() if k != "by_side"},
        "equity": [[int(times[i]), round(float(equity[i]), 2)] for i in idx],
        "trade_pnls": [t["pnl"] for t in trades if not t["open"]],
        "daily": daily,  # {days, equity} at each trade day's end, full precision: lets runs be combined later
    }
    path = os.path.join(RUNS_DIR, f"{prov['run_id']}.json")
    tmp = f"{path}.{threading.get_ident()}.tmp"  # per thread: the same run saved by two requests at once does not collide
    with open(tmp, "w") as fh:
        json.dump(record, fh, default=str)
    with _SAVE_LOCK:  # Windows refuses os.replace onto a file another thread is replacing
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # held by another process (reader, antivirus): retry briefly
                if attempt == 19:
                    raise
                time.sleep(0.01 * (attempt + 1))
    return record


def load_run(run_id: str) -> Dict[str, Any]:
    if not run_id.isalnum():
        raise FileNotFoundError(run_id)
    with open(os.path.join(RUNS_DIR, f"{run_id}.json")) as fh:
        return json.load(fh)


def delete_runs(run_ids: List[str]) -> int:
    """Delete the given saved runs; returns how many existed and were removed."""
    removed = 0
    for rid in run_ids:
        if not (rid.isalnum() and len(rid) <= 64):  # ids are hex hashes; never a path
            raise ValueError(f"Invalid run id {rid!r}")
        path = os.path.join(RUNS_DIR, f"{rid}.json")
        if os.path.exists(path):
            os.remove(path)
            removed += 1
    return removed


def list_runs() -> List[Dict[str, Any]]:
    if not os.path.isdir(RUNS_DIR):
        return []
    out = []
    for name in os.listdir(RUNS_DIR):
        if name.endswith(".json"):
            try:
                r = load_run(name[:-5])
                m = r["metrics"]
            except (OSError, ValueError, KeyError):  # a stray or damaged file must not hide every other run
                continue
            out.append({"run_id": r["run_id"], "label": r["label"], "created_at": r["created_at"],
                        "dataset": r["data"]["filename"].split("/")[-1], "timeframe": r["data"]["timeframe"],
                        "start_date": r["data"]["start_date"], "end_date": r["data"]["end_date"],
                        "net_profit": m.get("net_profit"), "profit_factor": m.get("profit_factor"),
                        "total_trades": m.get("total_trades"), "max_drawdown_pct": m.get("max_drawdown_pct"),
                        "warnings": len(r["warnings"])})
    return sorted(out, key=lambda r: r["created_at"], reverse=True)


def _dist(pnls: List[float]) -> Optional[Dict[str, float]]:
    if not pnls:
        return None
    a = np.asarray(pnls, dtype=float)
    return {f"p{p}": round(float(np.percentile(a, p)), 2) for p in (5, 25, 50, 75, 95)} | {
        "top5_share_pct": round(float(np.sort(a)[-5:].sum() / a[a > 0].sum() * 100), 2) if (a > 0).any() else 0.0}


def _day_returns(daily: Optional[Dict[str, Any]], capital: float) -> Dict[int, float]:
    """Return of each trade day on the equity it started with, keyed by yyyymmdd."""
    if not daily or not daily.get("days"):
        return {}
    eq = np.asarray(daily["equity"], dtype=float)
    prev = np.concatenate(([capital], eq[:-1]))
    r = np.divide(eq - prev, prev, out=np.zeros(len(eq)), where=prev > 0)
    return dict(zip((int(d) for d in daily["days"]), r.tolist()))


def sharpe_difference(a_daily, a_capital: float, b_daily, b_capital: float) -> Optional[Dict[str, Any]]:
    """Ledoit & Wolf (2008) test of equal Sharpe ratios on the trade days both runs share. The two runs usually
    trade the same market on the same days, so their returns are correlated; the test uses that (a naive comparison
    of two Sharpe confidence intervals ignores it and is far too conservative)."""
    from backend.app.core.multitest import ledoit_wolf
    ra, rb = _day_returns(a_daily, a_capital), _day_returns(b_daily, b_capital)
    days = sorted(set(ra) & set(rb))
    if len(days) < 30:
        return None
    out = ledoit_wolf([ra[d] for d in days], [rb[d] for d in days], reps=1000)
    if out:
        out["common_days"] = len(days)
    return out


def upgrade_check(a_daily, a_capital: float, b_daily, b_capital: float) -> Optional[Dict[str, Any]]:
    """Should version B (the upgrade) replace version A (the original)? Upgrade procedure:
    each common day is a race; B passes only if (1) cumulative excess return B - A is positive in total and in the
    later half (stable, not one lucky stretch), (2) the excess curve's drawdown stays small, and (3) B itself makes
    money. The excess MDD found here is the stop level for a live side-by-side run: if B falls further behind A
    than this, stop the comparison."""
    ra, rb = _day_returns(a_daily, a_capital), _day_returns(b_daily, b_capital)
    days = sorted(set(ra) & set(rb))
    if len(days) < 30:
        return None
    x = np.array([rb[d] - ra[d] for d in days]) * 100.0  # percentage points per day
    cum = np.cumsum(x)
    mdd = float((np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:] - cum).max())
    half = len(x) // 2
    diff = x[np.abs(x) > 1e-12]
    b_ret = float(np.prod([1 + rb[d] for d in days]) - 1) * 100.0
    total, second = float(cum[-1]), float(x[half:].sum())
    crit = [
        {"name": "Excess return B − A positive, overall and in the later half", "pass": total > 0 and second > 0,
         "detail": f"{total:+.2f} pp total, {second:+.2f} pp in the second half"},
        {"name": "Drawdown of the excess curve smaller than its gain", "pass": mdd < total,
         "detail": f"max fall behind A {mdd:.2f} pp vs gain {total:+.2f} pp"},
        {"name": "B profitable on its own", "pass": b_ret > 0, "detail": f"B return {b_ret:+.2f}% on common days"},
    ]
    return {"common_days": len(days), "excess_total_pct": round(total, 4), "excess_second_half_pct": round(second, 4),
            "excess_mdd_pct": round(mdd, 4), "win_day_pct": round(float((diff > 0).mean() * 100), 2) if len(diff) else None,
            "b_return_pct": round(b_ret, 4), "excess_curve": np.round(cum, 4).tolist(), "days": days,
            "criteria": crit, "pass": all(c["pass"] for c in crit)}


def compare_runs(a_id: str, b_id: str) -> Dict[str, Any]:
    a, b = load_run(a_id), load_run(b_id)
    changes = []
    if a["code_sha256"] != b["code_sha256"]:
        changes.append({"group": "code", "field": "strategy code", "a": a["code_sha256"][:10], "b": b["code_sha256"][:10]})
        pa, pb = a.get("parameters", {}), b.get("parameters", {})
        for key in sorted(set(pa) | set(pb)):  # which tunable defaults the code change touched
            if pa.get(key) != pb.get(key):
                changes.append({"group": "parameters", "field": key, "a": pa.get(key), "b": pb.get(key)})
    for group in ("data", "settings"):
        for key in sorted(set(a[group]) | set(b[group])):
            if a[group].get(key) != b[group].get(key):
                changes.append({"group": group, "field": key, "a": a[group].get(key), "b": b[group].get(key)})
    if a["engine_version"] != b["engine_version"]:
        changes.append({"group": "engine", "field": "engine_version", "a": a["engine_version"], "b": b["engine_version"]})

    groups = sorted({c["group"] for c in changes} - {"parameters"})  # parameters detail the code change
    if not changes:
        verdict = "Identical inputs: results must match exactly."
    elif len(groups) == 1:
        verdict = f"Controlled comparison: only {groups[0]} changed, so the difference is attributable to it."
    else:
        verdict = (f"Not controlled: {', '.join(groups)} all changed. A better result does not isolate an "
                   "improvement — change one thing at a time.")

    metrics = []
    for k in COMPARE_METRICS:
        va, vb = a["metrics"].get(k), b["metrics"].get(k)
        delta = round(vb - va, 4) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
        metrics.append({"metric": k, "a": va, "b": vb, "delta": delta})

    return {
        "a": {"run_id": a["run_id"], "label": a["label"], "equity": a["equity"], "trade_pnl": _dist(a["trade_pnls"])},
        "b": {"run_id": b["run_id"], "label": b["label"], "equity": b["equity"], "trade_pnl": _dist(b["trade_pnls"])},
        "changes": changes,
        "changed_groups": groups,
        "controlled": len(groups) <= 1,
        "verdict": verdict,
        "metrics": metrics,
        "sharpe_test": sharpe_difference(a.get("daily"), a["metrics"].get("initial_capital") or 0.0,
                                         b.get("daily"), b["metrics"].get("initial_capital") or 0.0),
        "upgrade": upgrade_check(a.get("daily"), a["metrics"].get("initial_capital") or 0.0,
                                 b.get("daily"), b["metrics"].get("initial_capital") or 0.0),
    }
