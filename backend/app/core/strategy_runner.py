import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.core.operators import OPERATORS


class Signals(np.ndarray):
    """Signal array that can carry the strategy's own exit levels (from exits()) to the engine."""
    def __array_finalize__(self, obj):
        self.exits = getattr(obj, "exits", None)
        self.fills = getattr(obj, "fills", None)


def slice_signals(signals: np.ndarray, start: int, end: int) -> np.ndarray:
    """signals[start:end] with fill() events re-indexed to the window. Every window starts flat:
    a position opened before `start` is not carried in (array signals wait for the next change)."""
    out = signals[start:end]
    if start > 0 and signals[start - 1] != 0 and len(out):
        # ponytail: an entry signalled on bar start-1 for the next open is also skipped; it belongs to the prior window
        changed = np.flatnonzero(np.asarray(out) != signals[start - 1])
        out = out.copy()
        out[:changed[0] if len(changed) else len(out)] = 0.0
    fills = getattr(signals, "fills", None)
    if fills is not None:
        out = out.view(Signals)
        out.fills = [(b - start, p, x, r) for b, p, x, r in fills if start <= b < end]
    return out


def _to_signals(res, n: int) -> np.ndarray:
    if isinstance(res, pd.Series):
        signals = res.to_numpy(dtype=float)
    elif isinstance(res, (np.ndarray, list)):
        signals = np.asarray(res, dtype=float)
    else:
        raise TypeError(f"generate_signals returned unsupported type {type(res)}, expected numpy.ndarray or pandas.Series")
    if len(signals) != n:
        raise ValueError(f"Signals length ({len(signals)}) does not match dataframe length ({n})")
    return np.nan_to_num(signals, nan=0.0)


def strategy_parameters(func: Callable) -> Dict[str, Any]:
    """Tunable parameters = keyword arguments of generate_signals that have numeric defaults."""
    params = {}
    for name, p in list(inspect.signature(func).parameters.items())[1:]:
        if isinstance(p.default, (int, float)) and not isinstance(p.default, bool):
            params[name] = p.default
    return params


def compile_strategy(code_str: str) -> Tuple[Optional[Callable[..., np.ndarray]], Optional[str]]:
    """Compile user code once and return a validated signal function (or an error message).
    The function accepts parameter overrides: signal_fn(df, fast_period=10). Its defaults are
    exposed as signal_fn.parameters."""
    plots: Dict[str, Dict[str, Any]] = {}

    exit_levels: Dict[str, Optional[float]] = {}
    fill_log: List[Tuple[int, int, float, str]] = []

    def fill(bar, position, price, reason=""):
        """Explicit execution: after this call the position is `position` entries (1 long, -1 short,
        0 flat), filled at `price` on bar `bar`. Once used, the engine executes only these fills,
        exactly where the code says (entry on close, on next open, at a stop level, ...)."""
        fill_log.append((int(bar), int(position), float(price), str(reason)))

    def exits(stop=None, target=None, short_stop=None, short_target=None, basis="points"):
        """Stop / target from each entry, filled by the engine at the level (intrabar). basis: "points" (price
        points), "price" (% of the entry price), "capital" (% of initial capital, $ per entry) or "atr"
        (multiples of the Wilder ATR of the last completed bar before the entry; length = Properties ATR period). short_* default
        to the long values. Overrides the Properties stop loss / take profit."""
        if basis not in ("points", "price", "capital", "atr"):
            raise ValueError('exits(): basis must be "points", "price", "capital" or "atr"')
        vals = {"long_stop": stop, "long_target": target,
                "short_stop": stop if short_stop is None else short_stop,
                "short_target": target if short_target is None else short_target}
        for k, v in vals.items():
            if v is not None and not v > 0:
                raise ValueError(f"exits(): {k} must be a positive number")
        exit_levels.clear()
        exit_levels.update({k: (None if v is None else float(v)) for k, v in vals.items()}, basis=basis)

    def plot(name, series, pane="price"):
        """Draw a series on the chart: pane="price" overlays the candles, pane="lower" goes below them."""
        if pane not in ("price", "lower"):
            raise ValueError('plot pane must be "price" or "lower"')
        plots[str(name)] = {"values": np.asarray(series, dtype=float).ravel(), "pane": pane}

    scope = {"np": np, "numpy": np, "pd": pd, "pandas": pd, "plot": plot, "exits": exits, "fill": fill, **OPERATORS}
    try:
        exec(compile(code_str, "<strategy_input>", "exec"), scope)
    except Exception as e:
        return None, f"Runtime Error in strategy code: {str(e)}"
    func = scope.get("generate_signals")
    if not callable(func):
        return None, "Error: Function 'generate_signals(df)' was not defined in your code."

    try:
        defaults = strategy_parameters(func)
    except (TypeError, ValueError):
        defaults = {}

    def signal_fn(df: pd.DataFrame, **params) -> np.ndarray:
        plots.clear()  # plots and exits always belong to the most recent call
        exit_levels.clear()
        fill_log.clear()
        signals = _to_signals(func(df, **params), len(df)).view(Signals)
        signals.exits = dict(exit_levels) or None
        signals.fills = list(fill_log) if fill_log else None
        return signals

    signal_fn.parameters = defaults
    signal_fn.plots = plots
    return signal_fn, None


def detect_lookahead(signal_fn: Callable[..., np.ndarray], df: pd.DataFrame, signals: np.ndarray,
                     cuts=(0.5, 0.8), **params) -> Optional[str]:
    """Re-run the strategy on truncated history; a causal strategy must reproduce the same signals
    for every bar it can still see. Returns a warning naming the first bar that changed."""
    n = len(df)
    for frac in cuts:
        k = int(n * frac)
        if k < 2:
            continue
        try:
            partial = signal_fn(df.iloc[:k].copy(), **params)
        except Exception:
            continue  # this prefix is too short for the strategy; the other cuts are still checked
        if getattr(signals, "fills", None) is not None:  # explicit fills: compare the events, not the array
            full = [f for f in signals.fills if f[0] < k]
            part = [f for f in (partial.fills or []) if f[0] < k]
            j = next((j for j, (a, b) in enumerate(zip(full, part)) if a != b), min(len(full), len(part)))
            if j < max(len(full), len(part)):  # first differing fill, or the first extra one on either side
                i = min(x[0] for x in (full[j:j + 1] + part[j:j + 1]))
                return (f"LOOKAHEAD: fill at bar {i} ({df['timestamp'].iloc[i]}) changes when data after bar {k} is "
                        f"removed — the strategy reads future bars, so these results are not achievable.")
            continue
        diff = np.flatnonzero(~np.isclose(partial, signals[:k], equal_nan=True))
        if len(diff):
            i = int(diff[0])
            return (f"LOOKAHEAD: signal at bar {i} ({df['timestamp'].iloc[i]}) changes when data after bar {k} is "
                    f"removed — the strategy reads future bars, so these results are not achievable.")
    return None
