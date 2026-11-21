"""Trial registry: every optimization run on the same strategy logic and data adds its trials here.

Research on backtest overfitting (Bailey & Lopez de Prado; White; Harvey & Liu) counts every configuration
ever looked at, not only the ones in the current sweep: running Grid, then Stop / target, then News on the
same strategy is one search. The registry keeps that running total so the Deflated Sharpe can be computed
against it. Key = data selection + strategy code with the tunable parts blanked out (generate_signals
defaults and the exits() line), so applying a result with "Use" does not start a new count.
"""
import hashlib
import json
import os
import re
import threading
from typing import Any, Dict, Optional, Tuple

from backend.app.data.loader import DATA_DIR

PATH = os.path.join(DATA_DIR, "trials.json")
_LOCK = threading.Lock()


def strategy_key(code: str, dataset: Tuple) -> str:
    header = re.search(r"def\s+generate_signals\s*\([\s\S]*?\)\s*(->[^:]*)?:", code)
    body = code
    if header:  # defaults are what the optimizers change: ignore their values
        blank = re.sub(r"=\s*[-+0-9.eE]+", "=#", header.group(0))
        body = code.replace(header.group(0), blank)
    body = re.sub(r"^[ \t]*exits\(.*$", "", body, flags=re.M)
    body = "\n".join(line.rstrip() for line in body.splitlines() if line.strip())
    return hashlib.sha256((json.dumps(list(dataset)) + "\n" + body).encode()).hexdigest()[:16]


def _load() -> Dict[str, Any]:
    try:
        with open(PATH) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _save(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{threading.get_ident()}.tmp"  # per thread: concurrent saves do not collide
    with open(tmp, "w") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def record(code: str, dataset: Tuple, tool: str, n: int, effective: Optional[float] = None) -> Dict[str, Any]:
    """Add n trials from `tool`; returns the running totals for this strategy + data. effective: how many of them
    count as independent (correlated grid cells do not); unknown = all of them."""
    key = strategy_key(code, dataset)
    with _LOCK:
        reg = _load()
        entry = reg.setdefault(key, {"total": 0, "by_tool": {}, "dataset": list(dataset)})
        entry["effective"] = float(entry.get("effective", entry["total"])) + float(n if effective is None else effective)
        entry["total"] += int(n)
        entry["by_tool"][tool] = entry["by_tool"].get(tool, 0) + int(n)
        _save(PATH, reg)
    return {"key": key, "total": entry["total"], "effective": entry["effective"],
            "by_tool": dict(entry["by_tool"]), "this_run": int(n)}


def peek(code: str, dataset: Tuple) -> Dict[str, Any]:
    entry = _load().get(strategy_key(code, dataset), {})
    return {"total": entry.get("total", 0), "effective": float(entry.get("effective", entry.get("total", 0)))}


def reset(code: str, dataset: Tuple) -> None:
    key = strategy_key(code, dataset)
    with _LOCK:
        reg = _load()
        if reg.pop(key, None) is not None:
            _save(PATH, reg)


LOCKBOX_PATH = os.path.join(DATA_DIR, "lockbox.json")


def open_lockbox(code: str, dataset: Tuple) -> int:
    """Count one look at the lockbox (the final, untouched period) for this strategy logic and data; returns how
    many times it has now been opened. Tuned parameters do not reset the count: re-tuning after a look and
    looking again is exactly what makes a lockbox worthless."""
    key = strategy_key(code, dataset)
    with _LOCK:
        try:
            with open(LOCKBOX_PATH) as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            data = {}
        data[key] = data.get(key, 0) + 1
        _save(LOCKBOX_PATH, data)
        return data[key]
