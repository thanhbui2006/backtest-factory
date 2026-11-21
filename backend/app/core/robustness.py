"""Multi-asset comparison and plateau search: find a stable parameter region before optimizing.

1. Run the same code and parameter grid on several assets over their common date range and timeframe.
2. Score each grid cell by its WORST asset (an edge that only one market shows is suspect).
3. Plateau = connected cells whose whole +-1-step neighbourhood keeps >= plateau_frac of the best score;
   recommend its most robust cell (highest neighbourhood minimum), not the peak.
4. SPP (System Parameter Permutation, Walton 2014): the median over the whole grid is the unbiased
   estimate of what the strategy delivers; the best cell is not.
"""
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import ndimage

from backend.app.core import trials
from backend.app.core.optimizer import _evaluate, _pool, _require_success, bar_paths, build_grid, fitness_value
from backend.app.core.stress import best_of_n, edge_evidence, execution_mc, trade_removal
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings, add_liquidity_columns, wilder_atr
from backend.app.core.strategy_runner import Signals, compile_strategy, detect_lookahead, slice_signals
from backend.app.data.instruments import detect_instrument
from backend.app.data.loader import load_dataset, timeframe_rule

SCALE_FREE = ("profit_factor", "sharpe_ratio", "psr_pct", "return_over_drawdown")  # comparable across assets
# Break-even level of each fitness: plateau shares and "profitable" are measured above it (PF 1, PSR 50%, else 0).
# Without this a PF plateau at 70% of a 1.3 peak would admit losing cells (PF 0.91).
NEUTRAL = {"profit_factor": 1.0, "psr_pct": 50.0}
PF_CAP = 10.0  # a cell with no losing trade has an infinite PF; cap it so it cannot set the plateau threshold


def common_range(files: List[str], timeframe: str, start: Optional[str], end: Optional[str]):
    """Latest first and earliest last trade date over all files (inside the requested range). Trade dates, not bar
    times: a CME session that opens at 18:00 belongs to the next day, which is how the date filter cuts too."""
    firsts, lasts = [], []
    for f in files:
        day = load_dataset(f, timeframe, start, end)["trade_day"]
        firsts.append(int(day.iloc[0]))
        lasts.append(int(day.iloc[-1]))
    lo, hi = max(firsts), min(lasts)
    if lo >= hi:
        raise ValueError("The files have no overlapping date range")
    fmt = lambda d: f"{d // 10000:04d}-{d // 100 % 100:02d}-{d % 100:02d}"
    return fmt(lo), fmt(hi)


def asset_settings(base: Dict[str, Any], filename: str) -> Dict[str, Any]:
    """Point value and tick size come from each file's instrument; an unknown one (e.g. a crypto pair) trades at
    point value 1, as the data picker does. Everything else is shared."""
    inst = detect_instrument(filename.split("/")[-1])
    if not inst:
        return dict(base, point_value=1.0)
    return dict(base, point_value=inst["point_value"], tick_size=inst["tick_size"])


def _score(m: Optional[Dict[str, Any]], fitness: str, min_trades: int) -> float:
    """Fitness above its break-even level (PF - 1, PSR - 50, else the value itself); -inf = too few trades."""
    if not m or (m.get("total_trades") or 0) < min_trades:
        return -math.inf
    v = fitness_value(m, fitness)
    if fitness == "profit_factor":
        v = min(v, PF_CAP)
    return v - NEUTRAL.get(fitness, 0.0)


def plateau(score: np.ndarray, frac: float) -> Dict[str, Any]:
    """score: grid-shaped array (-inf = invalid). Neighbourhood minimum over +-1 step on every axis (edges
    reuse themselves); stable cells keep >= frac of the best score; the plateau is the largest connected group."""
    finite = np.isfinite(score)
    if not finite.any():
        return {"found": False, "reason": "no cell has enough trades"}
    best = float(score[finite].max())
    if best <= 0:
        return {"found": False, "best": best, "reason": "no cell is profitable on every asset"}
    floor = np.where(finite, score, -np.inf)
    neigh = ndimage.minimum_filter(floor, size=3, mode="nearest")
    stable = neigh >= frac * best
    labels, k = ndimage.label(stable)
    if k == 0:
        return {"found": False, "best": best, "reason": f"no cell whose neighbours all keep {frac:.0%} of the best"}
    sizes = np.bincount(labels.ravel())[1:]
    lab = int(np.argmax(sizes)) + 1
    region = labels == lab
    # most robust cell: highest neighbourhood minimum, ties broken by the cell's own score
    cand = np.flatnonzero(region.ravel())
    centre = np.unravel_index(int(cand[np.lexsort((score.ravel()[cand], neigh.ravel()[cand]))[-1]]), score.shape)
    return {"found": True, "best": best, "size": int(sizes[lab - 1]), "size_pct": round(100.0 * sizes[lab - 1] / score.size, 1),
            "centre_index": [int(i) for i in centre],
            # on the grid boundary the stable region may continue outside it: widen that range
            "on_edge": any(n > 1 and i in (0, n - 1) for i, n in zip(centre, score.shape)), "centre_score": float(score[centre]),
            "centre_neighbour_min": float(neigh[centre]), "region": region, "neigh": neigh}


def multi_asset(files: List[str], code: str, settings: StrategySettings, ranges, timeframe: str = "15m",
                start: Optional[str] = None, end: Optional[str] = None, fitness: str = "profit_factor",
                min_trades: int = 30, plateau_frac: float = 0.7, workers: Optional[int] = None) -> Dict[str, Any]:
    if len(files) < 2:
        raise ValueError("Pick at least 2 files")
    if fitness not in SCALE_FREE:
        raise ValueError(f"fitness must be scale-free to compare assets: {SCALE_FREE}")
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    combos = build_grid(ranges, fn.parameters)
    names = list(ranges)
    axes = [sorted({c[k] for c in combos}) for k in names]
    shape = tuple(len(a) for a in axes) or (1,)
    lo, hi = common_range(files, timeframe, start, end)
    tasks = [dict(fn.parameters)] + combos  # first task: the code's defaults

    per_asset, scores = [], []
    off = NEUTRAL.get(fitness, 0.0)  # scores are stored above break-even; reported values add it back
    for f in files:
        dataset = (f, timeframe, lo, hi)
        n = len(load_dataset(*dataset))
        with _pool(dataset, code, asset_settings(settings.to_dict(), f), workers) as pool:
            out = list(pool.map(_evaluate, [(0, n, p, None) for p in tasks], chunksize=4))
        _require_success(out)
        registry = trials.record(code, (f, timeframe, start, end), "multi-asset", len(combos))
        default, grid = out[0], out[1:]
        s = np.array([_score(r.get("metrics"), fitness, min_trades) for r in grid]).reshape(shape)
        scores.append(s)
        valid = s[np.isfinite(s)]
        per_asset.append({"file": f, "instrument": (detect_instrument(f.split("/")[-1]) or {}).get("symbol"),
                          "bars": n, "default": default.get("metrics"), "default_error": default.get("error"),
                          "spp_median": float(np.median(valid)) + off if valid.size else None,
                          "spp_profitable_pct": round(100.0 * float(np.mean(valid > 0)), 1) if valid.size else None,
                          "best": float(valid.max()) + off if valid.size else None,
                          "metrics": [r.get("metrics") for r in grid]})

    stack = np.stack(scores)
    worst = stack.min(axis=0)
    median = np.median(stack, axis=0)
    p = plateau(worst, plateau_frac)
    for k in ("best", "centre_score", "centre_neighbour_min"):  # back to the fitness' own units
        if k in p:
            p[k] += off
    rec = None
    if p.get("found"):
        idx = p.pop("centre_index")
        p.pop("region"), p.pop("neigh")
        flat = int(np.ravel_multi_index(idx, shape)) if names else 0
        rec = {"params": combos[flat], "per_asset": [a["metrics"][flat] for a in per_asset]}
    else:
        p.pop("region", None), p.pop("neigh", None)
    for a in per_asset:
        a.pop("metrics")
    fin = lambda x: None if not np.isfinite(x) else round(float(x) + off, 4)
    return {
        "fitness": fitness, "timeframe": timeframe, "start": lo, "end": hi, "min_trades": min_trades,
        "params": names, "axes": axes, "combinations": len(combos), "plateau_frac": plateau_frac,
        "assets": per_asset, "plateau": p, "recommended": rec, "trials_registry": registry,
        "spp_worst_median": fin(np.median(worst[np.isfinite(worst)])) if np.isfinite(worst).any() else None,
        # flat grid for heatmaps: params..., worst, median, one score per asset
        "grid": [[c[k] for k in names] + [fin(w), fin(m)] + [fin(s.ravel()[i]) for s in scores]
                 for i, (c, w, m) in enumerate(zip(combos, worst.ravel(), median.ravel()))],
    }


# ---------------------------------------------------------------- fixed-parameter robustness tests
KEYS = ("net_profit", "profit_factor", "sharpe_ratio", "max_drawdown_pct", "total_trades")


def _run(df, signals, settings: Dict[str, Any], intrabar=None) -> Dict[str, Any]:
    return StrategyEngine(StrategySettings(**settings)).run(df, signals, intrabar)


def breakeven_cost(df, signals, settings: Dict[str, Any], intrabar=None) -> Dict[str, Any]:
    """Net profit with no commission and no slippage, spread over every contract traded: the round-turn cost per
    contract that would take the result to zero. Exact for fixed size; approximate when size follows equity."""
    real = _run(df, signals, settings, intrabar)
    free = _run(df, signals, dict(settings, commission_value=0.0, slippage_value=0.0), intrabar)
    closed = [t for t in free["trades"] if not t["open"]]
    qty = float(sum(t["qty"] for t in closed))
    net0 = sum(t["pnl"] for t in closed)
    net = sum(t["pnl"] for t in real["trades"] if not t["open"])
    cost = net0 - net
    return {"gross_net": round(net0, 2), "net": round(net, 2), "contracts": qty,
            "cost_per_rt": round(cost / qty, 4) if qty else None,
            "breakeven_per_rt": round(net0 / qty, 4) if qty else None,
            "cost_multiple": round(net0 / cost, 2) if cost > 0 else None,  # current costs x this = zero profit
            "exact": settings.get("order_size_type") == "fixed"}


def timeframe_shift(dataset, signal_fn, settings: Dict[str, Any], params=None) -> Optional[List[Dict[str, Any]]]:
    """Same strategy with every bar boundary moved later by a quarter, half and three quarters of a bar.
    A real edge does not depend on which minute a bar closes."""
    filename, timeframe, start, end = dataset
    rule = timeframe_rule(timeframe)
    if rule is None:
        return None
    minutes = int(pd.Timedelta(rule).total_seconds() // 60)
    shifts = sorted({max(1, round(minutes * k / 4)) for k in (1, 2, 3)} - {minutes})
    if minutes < 2:
        return None
    rows = []
    for s in [0] + shifts:
        df = load_dataset(filename, timeframe, start, end, shift_min=s)
        m = _run(df, signal_fn(df.copy(), **(params or {})), settings, bar_paths(dataset, df, settings))["metrics"]
        rows.append({"shift_min": s, **{k: m.get(k) for k in KEYS}})
    return rows


def noise_test(df, signal_fn, settings: Dict[str, Any], sims: int = 30, frac: float = 0.1, seed: int = 0,
               params=None) -> Dict[str, Any]:
    """Add Gaussian noise of frac x ATR(14) to every open/high/low/close, keep the bar consistent, round to the
    tick, recompute the signals and rerun. An edge fitted to exact historical ticks falls apart."""
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    atr = wilder_atr(h.copy(), l, c, 14)
    sigma = frac * np.where(np.isfinite(atr), atr, h - l)
    tick = settings.get("tick_size") or 0
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(sims):
        x = [v + rng.normal(0.0, 1.0, len(v)) * sigma for v in (o, h, l, c)]
        if tick > 0:
            x = [np.round(v / tick) * tick for v in x]
        no, nh, nl, nc = x
        nh, nl = np.maximum.reduce([no, nh, nl, nc]), np.minimum.reduce([no, nh, nl, nc])
        nd = df.copy()
        nd["open"], nd["high"], nd["low"], nd["close"] = no, nh, nl, nc
        m = _run(nd, signal_fn(nd.copy(), **(params or {})), settings)["metrics"]
        out.append({k: m.get(k) for k in KEYS})
    nets = np.array([r["net_profit"] for r in out], dtype=float)
    return {"sims": sims, "frac_atr": frac, "profitable_pct": round(100.0 * float(np.mean(nets > 0)), 1),
            "net_median": round(float(np.median(nets)), 2), "net_p10": round(float(np.percentile(nets, 10)), 2),
            "nets": [round(float(v), 2) for v in nets]}


def random_entries(df, signals, base_trades, settings: Dict[str, Any], sims: int = 100, seed: int = 0,
                   intrabar=None) -> Optional[Dict[str, Any]]:
    """Null model: the same trades (count, side, bars held) and the same flat gaps, shuffled in time. The strategy's
    exits() levels still apply. p = share of random runs that earn at least as much as the strategy."""
    t = df["unix_time"].to_numpy()
    closed = [x for x in base_trades if not x["open"]]
    if len(closed) < 5:
        return None
    ent = np.searchsorted(t, [x["entry_unix"] for x in closed])
    ext = np.searchsorted(t, [x["exit_unix"] for x in closed])
    lens = np.maximum(1, ext - ent)
    sides = np.array([1.0 if x["side"] == "BUY" else -1.0 for x in closed])
    n = len(t)
    free = n - int(lens.sum())
    if free < 0:
        return None
    rng = np.random.default_rng(seed)
    exits = getattr(signals, "exits", None)
    nets = []
    for _ in range(sims):
        order = rng.permutation(len(lens))
        gaps = rng.multinomial(free, np.ones(len(lens) + 1) / (len(lens) + 1))  # random flat stretches, same total
        sig = np.zeros(n)
        pos = 0
        for k, j in enumerate(order):
            pos += gaps[k]
            sig[pos:pos + lens[j]] = sides[j]
            pos += lens[j]
        sig = sig.view(Signals)
        sig.exits, sig.fills = exits, None
        # closed trades only, the same measure as `actual` below (an open trade at the end has no result yet)
        nets.append(sum(x["pnl"] for x in _run(df, sig, settings, intrabar)["trades"] if not x["open"]))
    nets = np.array(nets, dtype=float)
    actual = sum(x["pnl"] for x in closed)
    return {"sims": sims, "actual_net": round(actual, 2), "random_median": round(float(np.median(nets)), 2),
            "random_p95": round(float(np.percentile(nets, 95)), 2),
            "p_value": round(float((np.sum(nets >= actual) + 1) / (sims + 1)), 4),
            "nets": [round(float(v), 2) for v in nets]}


# ---------------------------------------------------------------- scorecard
GATES = {  # fixed before any run; shown next to every result
    "cost_multiple": 2.0,        # still profitable at 2x the current commission + slippage
    "noise_profitable_pct": 80.0,
    "random_p": 0.05,
    "lockbox_pf": 1.0,
    "lockbox_min_trades": 30,    # fewer lockbox trades: shown, not scored
    "shift_keep": 0.5,           # median shifted net >= half the original
    "best_random_p": 0.05,       # best of N random strategies (N = effective trials so far)
    "mc_sims": 100,              # execution / parameter Monte Carlo runs
    "soft_fail_limit": 3,        # soft failures: 0 PASS, 1-2 WEAK, 3+ FAIL; any hard failure is FAIL
}


def _lockbox_ok(lb: Dict[str, Any]) -> bool:
    """Profitable, with PF at the gate. No PF means no losing trade: the ratio is undefined, not bad."""
    pf = lb["profit_factor"]
    return (lb["net_profit"] or 0) > 0 and (pf is None or pf >= GATES["lockbox_pf"])


def trial_count(code: str, *datasets) -> int:
    """Effective trials of this strategy on this data: the sweep may be registered on the full range while the
    lockbox validates on a shorter one, so take the largest count over the given ranges."""
    return max(1, int(round(max(trials.peek(code, d)["effective"] for d in datasets))))


def validate(filename: str, timeframe: str, start: Optional[str], end: Optional[str], code: str,
             settings: StrategySettings, min_trades: int = 100, lockbox_start: Optional[str] = None,
             noise_sims: int = 30, random_sims: int = 100, jitter_keys=None) -> Dict[str, Any]:
    """Fixed-parameter scorecard on the research period (everything before lockbox_start), then one look at the
    lockbox. Grid-level statistics (DSR, PBO, SPA, RAS, plateau) come from the Grid and Multi-asset modes."""
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    s = settings.to_dict()
    research_end = end
    if lockbox_start:
        research_end = (pd.Timestamp(lockbox_start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    dataset = (filename, timeframe, start, research_end)
    df = load_dataset(*dataset)
    signals = fn(df.copy())
    intrabar = bar_paths(dataset, df, s)  # like the backtest; the noise runs have changed prices, so no finer path
    base = _run(df, signals, s, intrabar)
    m = base["metrics"]
    out = {"research": {"start": str(df["dt"].iloc[0]), "end": str(df["dt"].iloc[-1]), "bars": len(df),
                        **{k: m.get(k) for k in KEYS}}, "gates": dict(GATES, min_trades=min_trades)}
    out["lookahead"] = detect_lookahead(fn, df, signals)
    out["cost"] = breakeven_cost(df, signals, s, intrabar)
    out["timeframe_shift"] = timeframe_shift(dataset, fn, s)
    out["noise"] = noise_test(df, fn, s, sims=noise_sims, frac=0.1)
    out["random"] = random_entries(df, signals, base["trades"], s, sims=random_sims, intrabar=intrabar)
    n_eff = trial_count(code, (filename, timeframe, start, end), dataset)
    out["best_of_random"] = best_of_n(out["random"], n_eff)  # the same engine-run random rivals
    out["edge_evidence"] = edge_evidence(base["equity"], df["trade_day"].to_numpy(), float(s["initial_capital"]),
                                         n_eff, out["best_of_random"])
    out["execution_mc"] = execution_mc(df, fn, settings, sims=GATES["mc_sims"], intrabar=intrabar,
                                       jitter_keys=set(jitter_keys) if jitter_keys is not None else None)
    out["trade_removal"] = trade_removal(base["trades"], s.get("order_size_type") == "percent_of_equity",
                                         float(s["initial_capital"]))
    out["fill_coverage"] = m.get("fill_coverage")
    if lockbox_start:
        full = load_dataset(filename, timeframe, start, end)
        if s.get("slippage_type") == "impact" or s.get("max_volume_pct"):
            full = add_liquidity_columns(full)  # the lockbox window keeps the lookbacks from before its start
        day = int(pd.Timestamp(lockbox_start).strftime("%Y%m%d"))  # same trade-date rule as the research cut
        k = int(np.argmax(full["trade_day"].to_numpy() >= day)) if (full["trade_day"] >= day).any() else len(full)
        if k >= len(full):
            raise ValueError("No bars on or after the lockbox date")
        window = full.iloc[k:].reset_index(drop=True)  # signals from the whole history, trades only in the lockbox
        paths = bar_paths((filename, timeframe, start, end), full, s)
        lm = _run(window, slice_signals(fn(full.copy()), k, len(full)), s,
                  None if paths is None else (paths[0], paths[1][k:]))["metrics"]
        out["lockbox"] = {"start": str(window["dt"].iloc[0]), "end": str(window["dt"].iloc[-1]), "bars": len(window),
                          "opened": trials.open_lockbox(code, (filename, timeframe, lockbox_start)),
                          **{x: lm.get(x) for x in KEYS}}

    c, sh, nz, lb = out["cost"], out["timeframe_shift"], out["noise"], out.get("lockbox")
    net = m.get("net_profit") or 0
    # (name, pass / None = not enough data, detail, hard). Hard: any failure = FAIL. Soft: 1-2 failures = WEAK.
    checks = [
        ("No lookahead", out["lookahead"] is None, "signals unchanged when future bars are removed", True),
        (f"≥ {min_trades} trades", (m.get("total_trades") or 0) >= min_trades, f"{m.get('total_trades')} trades", True),
        ("Profitable", net > 0, f"net {m.get('net_profit')}", True),
        (f"Survives {GATES['cost_multiple']:g}× costs", (c["cost_multiple"] or 0) >= GATES["cost_multiple"] if c["gross_net"] > 0 else False,
         f"break-even at {c['cost_multiple']}× current costs ({c['breakeven_per_rt']} $/contract round turn)"
         if c["cost_multiple"] else "no costs set: enter commission and slippage so this can be tested", True),
    ]
    if sh:
        shifted = [r["net_profit"] or 0 for r in sh if r["shift_min"]]
        med = float(np.median(shifted))
        # no trade at all on shifted bars: the rules are tied to clock times, so the test says nothing about the edge
        untestable = all(not r["total_trades"] for r in sh if r["shift_min"])
        checks.append((f"Bar-boundary shift: median ≥ {GATES['shift_keep']:.0%} of the original",
                       None if untestable else net > 0 and med >= GATES["shift_keep"] * net,
                       "no trades on shifted bars: the rules use exact clock times, not scored" if untestable else
                       ", ".join(f"+{r['shift_min']}m: {r['net_profit']}" for r in sh), False))
    checks.append((f"Noise: ≥ {GATES['noise_profitable_pct']:g}% of runs profitable", nz["profitable_pct"] >= GATES["noise_profitable_pct"],
                   f"{nz['profitable_pct']}% of {nz['sims']} runs, median net {nz['net_median']}", False))
    # Edge against luck: two tests of the same question (is the result more than the best of the N tries?) on the
    # same trades, so they are dependent. Combined with the harmonic mean p-value (Wilson 2019), valid under any
    # dependence, and scored once; the parts are shown as information.
    INFO = "info"
    br, ev = out["best_of_random"], out["edge_evidence"]
    if ev["p_combined"] is not None:
        checks.append((f"Edge beyond luck after {ev['n_trials']:g} trials (combined p < {GATES['best_random_p']:g})",
                       ev["p_combined"] < GATES["best_random_p"],
                       f"combined p = {ev['p_combined']:.4g} (harmonic mean of the two rows below)", False))
    if br:
        checks.append((f"· Best of {br['n_strategies']} random-timing rivals", br["p_value"] < GATES["best_random_p"],
                       f"p = 1 − (1 − {br['p_single']})^{br['n_strategies']} = {br['p_value']} ({br['tail']} tail of "
                       f"{br['runs']} engine runs); rivals: median {br['random_median']}, best-of-N median "
                       f"{br['best_of_n_median']}; this {br['actual_net']}", INFO))
    if ev["dsr_pct"] is not None:
        checks.append((f"· Deflated Sharpe ({ev['n_trials']:g} effective trials)", ev["dsr_pct"] >= 95.0,
                       f"DSR {ev['dsr_pct']}%: P(true daily Sharpe > the best of {ev['n_trials']:g} no-edge tries, "
                       f"{ev['sr0_ann']} annualized) given skew {ev['skew']} and kurtosis {ev['kurtosis']} over "
                       f"{ev['days']} days", INFO))
    mc = out["execution_mc"]
    checks.append(("Execution / parameter Monte Carlo", mc["pass"],
                   f"5th pct net {mc['net_profit']['p5']} vs original {mc['original']['net_profit']} (need ≥ half); "
                   f"95th pct DD {mc['max_drawdown_pct']['p95']}% vs {mc['original']['max_drawdown_pct']}% (need ≤ 1.5×); "
                   f"costs ×1–{mc['cost_max']:g}, {mc['skip_p']:.0%} trades skipped"
                   + (f", ±{mc['jitter']:.0%} on {', '.join(mc['nudged'])}" if mc["nudged"] else ""), False))
    tr = out["trade_removal"]
    if tr and tr["survives_top5pct"] is not None:
        five = next(r for r in tr["rows"] if r["removed"] == "top 5%")
        checks.append(("Profitable without its top 5% winners", tr["survives_top5pct"],
                       f"net {five['net_profit']} after removing {five['trades_removed']} trades; top trade = "
                       f"{tr['top_trade_share_pct']}% of profit. Not scored: trend systems live on a few winners", INFO))
    fc = out["fill_coverage"]
    if fc and fc["protective_exits"]:
        flips = (fc["ambiguous_pnl_low"] <= 0) != (fc["ambiguous_pnl_high"] <= 0)
        amb = 100.0 - (fc["resolved_pct"] or 0.0)
        checks.append(("Stop / target fills not decided by the OHLC guess", not (amb > 5.0 or flips),
                       f"{amb:.1f}% of {fc['protective_exits']} stop/target exits ambiguous; net range "
                       f"{fc['ambiguous_pnl_low']} … {fc['ambiguous_pnl_high']}. Not scored: turn on the bar magnifier "
                       "to resolve it", INFO))
    if lb:
        enough = (lb["total_trades"] or 0) >= GATES["lockbox_min_trades"]
        checks.append(("Lockbox profitable",
                       _lockbox_ok(lb) if enough else None,
                       f"net {lb['net_profit']}, PF {lb['profit_factor']}, {lb['total_trades']} trades, opened {lb['opened']}×"
                       + ("" if enough else f" — fewer than {GATES['lockbox_min_trades']} trades: not scored"), False))
    out["checks"] = [{"name": n, "pass": None if ok is None else bool(ok), "detail": d, "hard": h is True,
                      "info": h == "info"} for n, ok, d, h in checks]
    hard_fail = any(x["hard"] and x["pass"] is False for x in out["checks"])
    soft_fail = sum(not x["hard"] and not x["info"] and x["pass"] is False for x in out["checks"])
    out["soft_failures"] = soft_fail
    out["verdict"] = "FAIL" if hard_fail or soft_fail >= GATES["soft_fail_limit"] else ("WEAK" if soft_fail else "PASS")
    return out
