"""Execution overlay: keep a strategy's decisions, time their execution with a fast signal on finer bars.

Base execution (what the engine does with array signals): a position change decided at the close of main bar i
fills at the open of bar i+1. The overlay starts watching the finer bars of the same file from that moment and
fills when the fast signal agrees, at market once price has run `chase` ticks the order's way (0 = off), or at the
open after max_wait fine bars at the latest (urgency):
- pullback: after `n` consecutive fine bars against the order (a buy waits for down bars), at the next fine open.
  This is Zarattini & Pagani (2026): a short-term reversal is informational alpha for the slower strategy.
- limit: a limit `offset` ticks better than the base price, filled only when a fine bar trades at least one tick
  through it (a touch may not fill: queue position), at the bar's open if it gaps through; otherwise at market when
  the wait runs out.
A decision still pending when the strategy's next decision arrives is cancelled (missed); a fill never waits into
another session. Both runs go through the same engine as explicit fills, so costs and accounting are identical;
limit fills also pay the slippage setting, which understates the limit modes rather than flattering them.
"""
import itertools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.core.metrics import daily_pnl
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings, add_liquidity_columns
from backend.app.core.strategy_runner import Signals, compile_strategy
from backend.app.data.loader import load_dataset, timeframe_rule

KEYS = ("net_profit", "profit_factor", "sharpe_ratio", "max_drawdown_pct", "total_trades", "win_rate_pct")


def _minutes(tf: str) -> int:
    rule = timeframe_rule(tf)
    return int(pd.Timedelta(rule).total_seconds() // 60) if rule else 1


def _check(settings: StrategySettings, signals) -> None:
    s = settings
    if getattr(signals, "fills", None) is not None:
        raise ValueError("Execution overlay times array signals; this strategy places its own fill() orders")
    if getattr(signals, "exits", None) or s.stop_loss_pct or s.take_profit_pct or s.trailing_stop_pct:
        raise ValueError("Execution overlay needs signal-driven exits: remove exits() and the Properties stop / target / trailing")
    if s.news_before_min or s.news_after_min or s.skip_event_days or s.process_orders_on_close or s.pyramiding != 1:
        raise ValueError("Execution overlay runs with next-bar-open fills, pyramiding 1 and no news blackout or skipped days")


def targets(signals: np.ndarray, direction: str) -> np.ndarray:
    t = np.sign(np.nan_to_num(np.asarray(signals, dtype=float)))
    return {"long_only": np.maximum(t, 0), "short_only": np.minimum(t, 0)}.get(direction, t)


def decisions(tgt: np.ndarray) -> List[Tuple[int, int]]:
    """(bar whose close decides, new target) for every change; it executes from bar + 1."""
    prev = np.r_[0.0, tgt[:-1]]
    idx = np.flatnonzero(tgt != prev)
    return [(int(i), int(tgt[i])) for i in idx if i + 1 < len(tgt)]


class _Fine:
    def __init__(self, fine: pd.DataFrame):
        self.t = fine["unix_time"].to_numpy()
        self.o, self.h, self.l, self.c = (fine[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        self.day = fine["trade_day"].to_numpy()
        d = np.sign(self.c - self.o)
        self.up, self.dn = self._runs(d > 0), self._runs(d < 0)

    @staticmethod
    def _runs(flag: np.ndarray) -> np.ndarray:
        """Length of the run of True ending at each bar."""
        out = np.zeros(len(flag), dtype=np.int64)
        run = 0
        for i, f in enumerate(flag):
            run = run + 1 if f else 0
            out[i] = run
        return out


def _execute(fb: _Fine, start: int, side: int, cfg: Dict[str, Any], tick: float) -> Tuple[int, float, int]:
    """(fine bar, price, bars waited) for an order of sign `side` that may start at fine bar `start`."""
    w = int(cfg["max_wait"])
    last = min(start + w, len(fb.t) - 1)
    while last > start and fb.day[last] != fb.day[start]:  # never wait into the next session
        last -= 1
    chase = cfg.get("chase") or 0
    ref = fb.o[start]
    limit = ref - side * cfg.get("offset", 0) * tick
    runs = fb.dn if side > 0 else fb.up
    for k in range(start, last):
        if cfg["mode"] == "pullback":
            if min(runs[k], k - start + 1) >= int(cfg["n"]):  # n completed bars against the order, all after the decision
                return k + 1, fb.o[k + 1], k + 1 - start
        # a touch is not a fill (queue position): the market must trade one tick through the limit
        elif (side > 0 and fb.l[k] <= limit - tick) or (side < 0 and fb.h[k] >= limit + tick):
            px = min(limit, fb.o[k]) if side > 0 else max(limit, fb.o[k])  # gap through the limit fills at the open
            return k, px, k - start
        if chase and side * (fb.c[k] - ref) >= chase * tick:  # the move is leaving without us: take it at market
            return k + 1, fb.o[k + 1], k + 1 - start
    return last, fb.o[last], last - start


def build_fills(main: pd.DataFrame, fb: Optional[_Fine], tgt: np.ndarray, cfg: Optional[Dict[str, Any]], tick: float):
    """Explicit fills for the base (cfg None) or the overlay, plus one record per decision."""
    # true bar starts: a CME daily bar is labelled with its trade date but opens at 18:00 the evening before
    mt = main["unix_time"].to_numpy() if "bar_start" not in main else \
        ((main["bar_start"] - pd.Timestamp(0)) // pd.Timedelta(seconds=1)).to_numpy()
    o = main["open"].to_numpy(dtype=float)
    dec = decisions(tgt)
    fills, recs = [], []
    cur = 0
    for k, (i, new) in enumerate(dec):
        base_bar, base_px = i + 1, o[i + 1]
        if cfg is None:
            fills.append((base_bar, new, base_px, ""))
            cur = new
            continue
        side = int(np.sign(new - cur))
        rec = {"bar": base_bar, "side": side, "base_price": base_px}
        is_entry = abs(new) > abs(cur) or new * cur < 0
        is_exit = abs(new) < abs(cur) or new * cur < 0
        apply = {"both": True, "entries": is_entry, "exits": is_exit}[cfg["apply"]]
        if side == 0:
            continue
        start = int(np.searchsorted(fb.t, mt[base_bar]))
        if not apply or start >= len(fb.t):
            bar, px, waited = base_bar, base_px, 0
        else:
            fk, px, waited = _execute(fb, start, side, cfg, tick)
            bar = int(np.searchsorted(mt, fb.t[fk], side="right") - 1)
            nxt = dec[k + 1][0] + 1 if k + 1 < len(dec) else None
            if nxt is not None and bar >= nxt:  # the strategy changed its mind before this order filled
                recs.append({**rec, "missed": True})
                continue
            if fills and bar < fills[-1][0]:
                bar = fills[-1][0]
        fills.append((bar, new, float(px), "overlay" if waited or px != base_px else ""))
        recs.append({**rec, "missed": False, "price": float(px), "waited": waited,
                     "improve_ticks": side * (base_px - px) / tick})
        cur = new
    return fills, recs


def _run(main, tgt, fills, settings: StrategySettings):
    sig = tgt.astype(float).view(Signals)
    sig.exits, sig.fills = None, fills
    return StrategyEngine(settings).run(main, sig)


def compare(main: pd.DataFrame, fine: _Fine, tgt: np.ndarray, settings: StrategySettings, cfg: Dict[str, Any],
            base_out=None, boot: int = 2000, seed: int = 0) -> Dict[str, Any]:
    tick = settings.tick_size
    if base_out is None:
        base_out = _run(main, tgt, build_fills(main, None, tgt, None, tick)[0], settings)
    fills, recs = build_fills(main, fine, tgt, cfg, tick)
    out = _run(main, tgt, fills, settings)
    days = main["trade_day"].to_numpy()
    cap = settings.initial_capital
    diff = daily_pnl(out["equity"], days, cap) - daily_pnl(base_out["equity"], days, cap)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (boot, len(diff)))].mean(axis=1) if len(diff) else np.zeros(1)
    done = [r for r in recs if not r["missed"]]
    imp = np.array([r["improve_ticks"] for r in done]) if done else np.zeros(0)
    return {"cfg": cfg, "metrics": {k: out["metrics"].get(k) for k in KEYS},
            "net_diff": round(float(diff.sum()), 2),
            "daily_diff_ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
            "decisions": len(recs), "missed": len(recs) - len(done),
            "improve_ticks_mean": round(float(imp.mean()), 4) if imp.size else None,
            "improved_pct": round(100.0 * float(np.mean(imp > 0)), 1) if imp.size else None,
            "wait_mean": round(float(np.mean([r["waited"] for r in done])), 2) if done else None,
            "_daily": diff}


GRID = ([{"mode": "pullback", "n": n, "max_wait": w, "chase": ch}
         for n, w, ch in itertools.product((1, 2, 3), (2, 4, 8), (0, 8))]
        + [{"mode": "limit", "offset": off, "max_wait": w, "chase": ch}
           for off, w, ch in itertools.product((1, 2, 4), (2, 4, 8), (0, 8))])


def search(filename: str, timeframe: str, start, end, code: str, settings: StrategySettings, fine_tf: str = "1m",
           apply_to=("both", "entries", "exits"), holdout_pct: float = 30.0) -> Dict[str, Any]:
    """Every overlay configuration on the first (100 - holdout_pct)% of the data, ranked by net improvement over the
    base execution; the best few are then run on the holdout they were not picked on."""
    from backend.app.core import trials
    from backend.app.core.metrics import pbo_cscv
    fm, mm = _minutes(fine_tf), _minutes(timeframe)
    if timeframe_rule(timeframe) is None or fm >= mm or mm % fm:
        raise ValueError(f"The fine timeframe ({fine_tf}) must divide the strategy timeframe ({timeframe}) and be shorter")
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    main = load_dataset(filename, timeframe, start, end)
    if settings.slippage_type == "impact" or settings.max_volume_pct:
        main = add_liquidity_columns(main)  # the holdout window keeps the lookbacks from before its start
    fine = _Fine(load_dataset(filename, fine_tf, start, end))
    signals = fn(main.copy())
    _check(settings, signals)
    tgt = targets(signals, settings.direction)
    n = len(main)
    split = n - int(round(n * holdout_pct / 100.0)) if holdout_pct else n

    def part(a, b):
        return main.iloc[a:b].reset_index(drop=True), tgt[a:b]

    ins_df, ins_t = part(0, split)
    base = _run(ins_df, ins_t, build_fills(ins_df, None, ins_t, None, settings.tick_size)[0], settings)
    rows = []
    for apply in apply_to:
        for g in GRID:
            rows.append(compare(ins_df, fine, ins_t, settings, dict(g, apply=apply), base))
    pbo = pbo_cscv(np.column_stack([r.pop("_daily") for r in rows])) if len(rows) > 1 else None
    rows.sort(key=lambda r: r["net_diff"], reverse=True)
    if split < n:
        h_df, h_t = part(split, n)
        hb = _run(h_df, h_t, build_fills(h_df, None, h_t, None, settings.tick_size)[0], settings)
        for r in rows[:5]:
            h = compare(h_df, fine, h_t, settings, r["cfg"], hb)
            h.pop("_daily")
            r["holdout"] = h
    reg = trials.record(code, (filename, timeframe, start, end), "overlay", len(rows))
    return {"timeframe": timeframe, "fine_timeframe": fine_tf, "in_sample_bars": split, "holdout_bars": n - split,
            "holdout_start": str(main["dt"].iloc[split]) if split < n else None,
            "base": {k: base["metrics"].get(k) for k in KEYS}, "results": rows, "pbo": pbo, "trials_registry": reg}
