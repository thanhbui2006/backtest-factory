"""Parameter optimization and Walk-Forward Optimization (WFO).

Walk-forward optimization workflow:
1. Optimize the strategy's parameters on an in-sample (IS) window with a fitness function.
2. Trade the best combination unchanged on the following out-of-sample (OOS) window.
3. Slide (rolling) or extend (anchored) the IS window by one OOS step and repeat.
4. Judge the chain of OOS results against robustness criteria fixed *before* running.

Runs are spread over worker processes; each worker loads the dataset once (from the parquet
cache) and recompiles the strategy code, so only small task tuples cross process boundaries.
"""
import itertools
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.core.metrics import daily_pnl, deflated_sharpe, effective_trials, extremes_index, pbo_cscv, ras_sharpe, spa_test, trade_days_per_year
from backend.app.core import trials as trial_registry
from backend.app.core.stress import spp as _spp, matrix_block, wfm_windows
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings, add_liquidity_columns
from backend.app.core.strategy_runner import compile_strategy, slice_signals
from backend.app.data.loader import intrabar_paths, load_dataset

FITNESS = ("net_profit", "profit_factor", "sharpe_ratio", "return_over_drawdown", "psr_pct", "robust_sharpe", "custom")


def check_fitness(fitness: str, grid: bool = False) -> None:
    """A named fitness, or "custom:<formula>" over the result's metrics (stress.eval_metric).
    robust_sharpe needs every cell's neighbours, so only the full-grid optimization can rank by it."""
    if fitness == "robust_sharpe" and not grid:
        raise ValueError("robust_sharpe ranks a whole parameter grid (Optimize); walk-forward and the other tools "
                         "pick per window, use sharpe_ratio there")
    if fitness.startswith("custom:"):
        from backend.app.core.stress import check_metric
        check_metric(fitness[7:])
    elif fitness not in FITNESS or fitness == "custom":
        raise ValueError(f"fitness must be one of {FITNESS[:-1]} or custom:<formula>")
MAX_COMBINATIONS = 20000
MAX_MATRIX_BACKTESTS = 40000  # combos x in-sample windows over the whole matrix; 437k took hours on 5m data
SHOWN_ROWS = 300
SURFACE_METRICS = ("net_profit", "sharpe_ratio", "profit_factor", "max_drawdown_pct", "total_trades", "win_rate_pct")
SIGNAL_CACHE = 8
PBO_TRIALS = 2000  # combinations whose daily P&L feeds PBO / effective-trials (a random sample above this)  # full-history signal arrays kept per worker (tasks arrive grouped by combination)


@dataclass
class RobustnessCriteria:
    """Pass/fail hurdles; None disables a check."""
    min_avg_oos_net_profit: Optional[float] = 0.0
    min_avg_oos_profit_factor: Optional[float] = 1.1
    min_profitable_runs_pct: Optional[float] = 60.0
    max_single_run_profit_pct: Optional[float] = 50.0
    min_trades_per_oos_run: Optional[int] = 30
    min_wfe_pct: Optional[float] = 50.0
    max_oos_drawdown_pct: Optional[float] = 40.0  # Pardo / TradeStation WFO default


@dataclass
class WalkForwardConfig:
    is_days: int = 365
    oos_days: int = 91
    anchored: bool = False
    fitness: str = "profit_factor"
    min_is_trades: int = 30
    criteria: RobustnessCriteria = field(default_factory=RobustnessCriteria)


# ---------------------------------------------------------------- parameter grid
def build_grid(ranges: Dict[str, Dict[str, float]], defaults: Dict[str, Any]) -> List[Dict[str, Any]]:
    """ranges: {name: {"start", "stop", "step"}} (inclusive). Unlisted params keep their defaults.
    Integer defaults stay integers."""
    axes = []
    for name, r in ranges.items():
        if name not in defaults:
            raise ValueError(f"Unknown parameter '{name}'; strategy parameters are {list(defaults)}")
        start, stop, step = float(r["start"]), float(r["stop"]), float(r.get("step") or 0)
        if step > 0 and stop < start:
            raise ValueError(f"'{name}': start ({start:g}) is above stop ({stop:g}); for negative values start at the "
                             f"most negative one (e.g. -120 to -40)")
        if step <= 0:
            values = [start]
        else:
            if (stop - start) / step + 1 > MAX_COMBINATIONS:   # refuse before allocating a huge axis
                raise ValueError(f"'{name}': {int((stop - start) / step) + 1} values exceed the limit of {MAX_COMBINATIONS}; widen the step")
            values = list(np.arange(start, stop + step / 2, step))
        cast = int if isinstance(defaults[name], int) else float
        # an integer parameter with a fractional step would repeat values (1, 1.5 -> 1, 1): keep each value once
        axes.append([(name, v) for v in dict.fromkeys(cast(round(v, 10)) for v in values)])
    combos = [dict(defaults, **dict(c)) for c in itertools.product(*axes)] if axes else [dict(defaults)]
    if len(combos) > MAX_COMBINATIONS:
        raise ValueError(f"{len(combos)} combinations exceed the limit of {MAX_COMBINATIONS}; widen the steps")
    return combos


def fitness_value(m: Dict[str, Any], fitness: str) -> float:
    if fitness.startswith("custom:"):
        from backend.app.core.stress import eval_metric
        return eval_metric(fitness[7:], m)
    if fitness == "profit_factor" and m.get("profit_factor") is None:
        return math.inf if (m.get("net_profit") or 0) > 0 else -math.inf  # no losing trade
    if fitness == "robust_sharpe":
        v = m.get("robust_sharpe")
        return -math.inf if v is None else float(v)
    if fitness == "return_over_drawdown":
        dd = m.get("max_drawdown") or 0.0
        return m["net_profit"] / dd if dd > 0 else (m["net_profit"] if m["net_profit"] > 0 else -math.inf)
    return float(m.get(fitness, -math.inf))


def robust_sharpe_scores(combos: List[Dict[str, Any]], names: List[str], sharpe: List[Optional[float]],
                         sharpe2x: List[Optional[float]]) -> List[Dict[str, Optional[float]]]:
    """Robust Sharpe (the Development Lab's ranking): min(Sharpe at 2x costs, median Sharpe of the cell and its
    one-step neighbours along each swept axis). Rewards an edge that survives double costs AND sits on a plateau.
    Missing Sharpes (no trades) make the cell unrankable (None)."""
    axes = {k: sorted({c[k] for c in combos}) for k in names}
    at = {tuple(axes[k].index(c[k]) for k in names): i for i, c in enumerate(combos)}
    out = []
    for i, c in enumerate(combos):
        pos = tuple(axes[k].index(c[k]) for k in names)
        nb = []
        for d in range(len(names)):
            for step in (-1, 1):
                q = list(pos); q[d] += step
                j = at.get(tuple(q))
                if j is not None and sharpe[j] is not None:
                    nb.append(sharpe[j])
        own, two = sharpe[i], sharpe2x[i]
        med = None if own is None else float(np.median([own] + nb))
        out.append({"robust_sharpe": None if own is None or two is None else float(min(two, med)),
                    "sharpe_2x_costs": two, "neighbour_median_sharpe": med, "neighbours": len(nb)})
    return out


# ---------------------------------------------------------------- worker side
_W: Dict[str, Any] = {}


def bar_paths(dataset, df: pd.DataFrame, settings: Dict[str, Any]):
    """The finer price path inside each bar when the bar magnifier applies, as in a normal backtest."""
    if settings.get("bar_magnifier") and dataset[1] != "raw":
        return intrabar_paths(dataset[0], df, dataset[2], dataset[3])
    return None


def _require_success(results: List[Dict[str, Any]]) -> None:
    """One bad combination is skipped, but a strategy that fails on all of them has to say why."""
    if results and not any("metrics" in r for r in results):
        raise ValueError(f"The strategy failed on every run: {next(r['error'] for r in results if 'error' in r)}")


def _signals_of(fn, df: pd.DataFrame) -> np.ndarray:
    try:
        return fn(df.copy())
    except Exception as e:
        raise ValueError(f"Runtime Error in strategy code: {e}")


def _init_worker(dataset: Tuple[str, str, Optional[str], Optional[str]], code: str, settings: Dict[str, Any]) -> None:
    _W["df"] = load_dataset(*dataset)
    if settings.get("slippage_type") == "impact" or settings.get("max_volume_pct"):
        _W["df"] = add_liquidity_columns(_W["df"])  # on the whole history: windows must not restart the lookbacks
    _W["intrabar"] = bar_paths(dataset, _W["df"], settings)
    _W["fn"], _ = compile_strategy(code)
    _W["settings"] = settings


def _signals(params: Dict[str, Any]) -> np.ndarray:
    """Signals for the whole dataset, so every window sees the same history a full backtest would."""
    key = tuple(sorted(params.items()))
    cache = _W.setdefault("signals", {})
    if key not in cache:
        if len(cache) >= SIGNAL_CACHE:
            cache.pop(next(iter(cache)))
        cache[key] = _W["fn"](_W["df"].copy(), **params)
    return cache[key]


def _evaluate(task: Tuple[int, int, Dict[str, Any], Optional[float]]) -> Dict[str, Any]:
    """Run one parameter combination on bars [start, end) using full-history signals."""
    start, end, params, capital, *extra = task
    df = _W["df"]
    window = df.iloc[start:end].reset_index(drop=True)
    overrides = dict(extra[0]) if extra else {}
    want_daily = overrides.pop("_daily", False)  # also return the daily P&L (for PBO / effective trials)
    settings = dict(_W["settings"], **overrides)  # optional per-task settings overrides
    if capital is not None:
        settings["initial_capital"] = capital
    try:
        signals = slice_signals(_signals(params), start, end)
        intrabar = None
        if _W["intrabar"] is not None:
            prices, offsets = _W["intrabar"]
            intrabar = (prices, offsets[start:end + 1])
        out = StrategyEngine(StrategySettings(**settings)).run(window, signals, intrabar)
    except Exception as e:  # a bad combination should not kill the whole sweep
        return {"params": params, "error": str(e)}
    m = out["metrics"]
    result = {"params": params, "metrics": {k: m.get(k) for k in (
        "net_profit", "total_return_pct", "profit_factor", "sharpe_ratio", "psr_pct", "max_drawdown",
        "max_drawdown_pct", "total_trades", "win_rate_pct", "avg_trade", "final_capital",
        "returns_skew", "returns_kurtosis", "n_returns", "periods_per_year")}}
    if want_daily:
        start_eq = settings["initial_capital"]
        result["daily"] = daily_pnl(out["equity"], window["trade_day"].to_numpy(), start_eq).astype(np.float32)
    if capital is not None:  # OOS runs also return their equity for the stitched curve
        times = window["unix_time"].to_numpy()
        idx = extremes_index(out["equity"], buckets=80)  # <= 400 real bars, extremes kept
        result["equity"] = [[int(times[i]), round(float(out["equity"][i]), 2)] for i in idx]
    return result


def _pool(dataset, code, settings, workers: Optional[int]):
    n = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    return ProcessPoolExecutor(max_workers=n, initializer=_init_worker, initargs=(dataset, code, settings))


def _best(results: List[Dict[str, Any]], fitness: str, min_trades: int) -> Optional[Dict[str, Any]]:
    valid = [r for r in results if "metrics" in r and (r["metrics"]["total_trades"] or 0) >= min_trades]
    if not valid:
        return None
    return max(valid, key=lambda r: fitness_value(r["metrics"], fitness))


# ---------------------------------------------------------------- plain optimization
def optimize(dataset, code: str, settings: StrategySettings, ranges, fitness: str = "profit_factor",
             min_trades: int = 30, holdout_pct: float = 30.0, workers: Optional[int] = None,
             max_evals: Optional[int] = None, seed: int = 0) -> Dict[str, Any]:
    """Rank every combination on the first (100 - holdout_pct)% of the data, then report how each one did
    on the final holdout_pct% it was never ranked on. Combinations with fewer than min_trades in-sample
    trades are kept but always ranked below qualified ones: a 2-trade, 0-loss result is noise."""
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    check_fitness(fitness, grid=True)
    combos = build_grid(ranges, fn.parameters)
    df = load_dataset(*dataset)
    n = len(df)
    split = n - int(round(n * holdout_pct / 100.0)) if holdout_pct else n
    if split < 2:
        raise ValueError("Holdout leaves no in-sample data")
    sampled = len(combos)
    if max_evals and len(combos) > max_evals:  # random search: an unbiased sample of the grid, reproducible
        pick = np.random.default_rng(seed).choice(len(combos), size=max_evals, replace=False)
        combos = [combos[i] for i in sorted(pick)]
    # daily P&L for every combination, or for a reproducible random sample of PBO_TRIALS of them
    keep = set(range(len(combos))) if len(combos) <= PBO_TRIALS else \
        set(np.random.default_rng(seed + 1).choice(len(combos), size=PBO_TRIALS, replace=False).tolist())
    with _pool(dataset, code, settings.to_dict(), workers) as pool:
        # Rank on in-sample only; the holdout is never used for ranking, so it is only run for the rows shown.
        flat = list(pool.map(_evaluate, [(0, split, p, None, {"_daily": k in keep}) for k, p in enumerate(combos)],
                             chunksize=4))
        _require_success(flat)
        if fitness == "robust_sharpe":   # second in-sample pass at double commission and slippage
            s0 = settings.to_dict()
            dbl = {"commission_value": s0["commission_value"] * 2, "slippage_value": s0["slippage_value"] * 2}
            flat2 = list(pool.map(_evaluate, [(0, split, p, None, dbl) for p in combos], chunksize=4))
            sh = [f.get("metrics", {}).get("sharpe_ratio") for f in flat]
            sh2 = [f.get("metrics", {}).get("sharpe_ratio") for f in flat2]
            for f, extra in zip(flat, robust_sharpe_scores(combos, list(ranges), sh, sh2)):
                if "metrics" in f:
                    f["metrics"].update(extra)
        daily = [r["daily"] for r in flat if "daily" in r]
        rows, errors = [], 0
        for params, ins in zip(combos, flat):
            if "metrics" not in ins:
                errors += 1
                continue
            rows.append({"params": params, "metrics": ins["metrics"], "_daily": ins.get("daily"),
                         "qualified": (ins["metrics"]["total_trades"] or 0) >= min_trades})
        rows.sort(key=lambda r: (r["qualified"], fitness_value(r["metrics"], fitness)), reverse=True)
        if split < n:
            shown = rows[:SHOWN_ROWS]
            for row, out in zip(shown, pool.map(_evaluate, [(split, n, r["params"], None) for r in shown])):
                row["holdout"] = out.get("metrics")

    # Overfitting statistics over the trials (Bailey & Lopez de Prado): PBO by CSCV, and the Deflated Sharpe with
    # the effective number of independent trials (neighbouring grid points are highly correlated)
    dpy = _dpy(df)
    pbo, eff, spa, ras = _overfit_stats(daily, len(rows), days_per_year=dpy)
    deflate(rows[:SHOWN_ROWS], [r["metrics"] for r in rows], eff["n_eff"] if eff else None, sr0_ann=eff["sr0_ann"] if eff else None)
    registry = _register(code, dataset, "grid", len(rows), rows[:1], [r["metrics"] for r in rows], eff)
    discovery = discovery_stats(rows, dpy)
    best = rows[0] if rows and rows[0]["qualified"] else None
    # What is left of the best cell's Sharpe once the luck of the search is taken off: its in-sample daily Sharpe minus
    # the best Sharpe this search would show with no edge at all. No fitted constant. Measured on 312 real walk-forward
    # folds (6 strategies x 4 futures): raw in-sample Sharpe overstated the next year by 0.55 on average, this by -0.08
    # (slightly cautious); when the in-sample Sharpe was above 1 it still overstated by 0.33.
    d = best.get("_daily") if best else None
    if d is not None and eff and float(np.std(d)) > 0:
        sr = float(np.mean(d) / np.std(d) * math.sqrt(dpy))  # same annualisation as sr0_ann
        best["luck"] = {"sharpe_daily": round(sr, 2), "expected_best_of_noise": round(eff["sr0_ann"], 2),
                        "sharpe_net_of_luck": round(sr - eff["sr0_ann"], 2)}
    structure = None
    try:  # PCA / k-means / regression / k-NN on the grid; a diagnostic must never break the run
        from backend.app.core.result_ml import grid_structure
        fin = lambda v: float(v) if v is not None and math.isfinite(v) else (1e6 if v == math.inf else float("nan"))
        kept = [r for r in rows if r.get("_daily") is not None]
        structure = grid_structure([r["_daily"] for r in kept], [r["params"] for r in kept],
                                   [fin(fitness_value(r["metrics"], fitness)) for r in kept], list(ranges),
                                   [r["params"] for r in rows], [fin(fitness_value(r["metrics"], fitness)) for r in rows])
    except Exception as e:
        structure = {"error": str(e)}
    for r in rows:
        r.pop("_daily", None)
    names = list(ranges)  # the swept parameters, for the 3D view
    robust = None
    axes = [sorted({r["params"][k] for r in rows}) for k in names]
    if names and len(rows) == sampled and len(rows) == int(np.prod([len(a) for a in axes])) and len(rows) > 3:  # a full grid
        grid = np.full([len(a) for a in axes], -np.inf)
        cell = {}
        for r in rows:
            at = tuple(a.index(r["params"][k]) for a, k in zip(axes, names))
            cell[at] = r
            if r["qualified"]:
                grid[at] = min(fitness_value(r["metrics"], fitness), 10.0 if fitness == "profit_factor" else math.inf)
        found = robust_cell(grid)
        if found:
            robust = {"params": cell[found[0]]["params"], "neighbour_mean": round(found[1], 4),
                      "rank": rows.index(cell[found[0]]) + 1, "metrics": cell[found[0]]["metrics"]}
    surface = {"params": names, "metrics": list(SURFACE_METRICS),
               "rows": [[r["params"][k] for k in names] + [r["metrics"][k] for k in SURFACE_METRICS] + [r["qualified"]]
                        for r in rows]}
    return {
        "discovery": discovery, "structure": structure,
        "min_backtest": _minbtl(df, split, eff["n_eff"] if eff else len(rows)),
        # SPP (Walton 2014): every cell of the pre-set grid, in-sample, not just the winner
        "spp": _spp([r["metrics"] for r in rows]),
        "fitness": fitness, "combinations": len(combos), "grid_size": sampled, "best": best, "robust": robust, "surface": surface,
        "results": rows[:SHOWN_ROWS], "errors": errors, "pbo": pbo, "effective_trials": eff, "spa": spa, "ras": ras,
        "trials_registry": registry,
        "min_trades": min_trades, "qualified": sum(r["qualified"] for r in rows),
        "in_sample_start": str(df["dt"].iloc[0]), "holdout_start": str(df["dt"].iloc[split]) if split < n else None,
        "in_sample_bars": split, "holdout_bars": n - split,
    }


def _minbtl(df: pd.DataFrame, split: int, n_eff: float, target: float = 1.0) -> Dict[str, Any]:
    """Minimum backtest length (Bailey et al. 2014) for the in-sample span: with this many independent tries, an
    annual Sharpe of `target` cannot be told apart from the best of the tries' luck on less data than this."""
    from backend.app.core.timeseries import min_backtest_years
    years = (df["dt"].iloc[max(split - 1, 0)] - df["dt"].iloc[0]).days / 365.25
    need = min_backtest_years(n_eff, target)
    return {"n_eff": round(float(n_eff), 1), "target_sharpe": target, "years_needed": round(need, 2),
            "years_in_sample": round(years, 2), "enough": bool(years >= need)}


def robust_cell(score: np.ndarray):
    """Grid-shaped fitness (-inf = not enough trades) -> (index, neighbourhood mean) of the cell whose +-1-step
    neighbourhood has the best average: the middle of a plateau instead of the top of a spike. Unqualified cells
    count as the worst qualified value. None when nothing qualifies.
    Evidence (this project, 6 strategies x 4 futures, 312 walk-forward folds): out-of-sample Sharpe 0.229 against
    0.192 for the best cell, difference +0.037 with a 95% interval of [-0.015, +0.093]. Not proven better, never
    clearly worse; shown next to the best cell, not instead of it."""
    from scipy import ndimage
    ok = np.isfinite(score)
    if not ok.any():
        return None
    filled = np.where(ok, np.minimum(score, 1e12), score[ok].min())
    box = lambda a: ndimage.uniform_filter(a, size=3, mode="constant", cval=0.0)
    mean = np.where(ok, box(filled) / box(np.ones_like(filled)), -np.inf)  # average over the neighbours that exist
    idx = np.unravel_index(int(mean.argmax()), score.shape)
    return tuple(int(i) for i in idx), float(mean[idx])


def _register(code, dataset, tool: str, n: int, best: List[Dict[str, Any]], trials: List[Dict[str, Any]], eff=None):
    """Add this run's trials to the registry and deflate the best row's Sharpe by the running total
    (counting every trial as independent: an upper bound on the haircut)."""
    reg = trial_registry.record(code, dataset, tool, n, eff["n_eff"] if eff else None)
    if best:
        row = {"metrics": best[0]["metrics"]}
        deflate([row], trials, max(2.0, float(reg["total"])))
        reg["best_dsr_pct_all_searches"] = row["dsr_pct"]
    return reg


def _dpy(df: pd.DataFrame) -> float:
    return trade_days_per_year(df["trade_day"].to_numpy(), df["unix_time"].to_numpy())


def _overfit_stats(daily: List[np.ndarray], total: int, bench: Optional[int] = None, label: str = "",
                   days_per_year: float = 252.0):
    """PBO and the effective number of trials over every trial's daily P&L, and Hansen SPA / White RC of the
    other trials against trial `bench` (None = against not trading, 0 every day)."""
    if len(daily) < 2:
        return None, None, None, None
    pnl = np.column_stack(daily).astype(float)
    if bench is None:
        spa = spa_test(pnl)
    else:
        spa = spa_test(np.delete(pnl, bench, axis=1) - pnl[:, [bench]]) if pnl.shape[1] > 1 else None
    if spa:
        spa["benchmark"] = label or "not trading"
    return (pbo_cscv(pnl), effective_trials(pnl, total, days_per_year=days_per_year), spa,
            ras_sharpe(pnl, periods_per_year=days_per_year))


def discovery_stats(rows: List[Dict[str, Any]], days_per_year: float = 252.0, alpha: float = 0.05,
                    reps: int = 1000) -> Optional[Dict[str, Any]]:
    """Which configurations beat not trading, controlling for the search, three ways on the same in-sample daily P&L:
    - per configuration, one-sided p of the mean daily P&L > 0 with a Newey-West long-run deviation (days are not
      independent), adjusted by Holm (family-wise error), Benjamini-Hochberg and Benjamini-Yekutieli (false discovery
      rate; BY holds under any dependence; Harvey, Liu & Zhu 2016 use Holm and BHY);
    - Romano-Wolf StepM: the set that beats 0 with family-wise error alpha, from a joint bootstrap (keeps the
      correlation of the grid's cells, so it is less conservative than Holm);
    - CPCV (Lopez de Prado 2018): the out-of-sample Sharpe distribution of "pick the best in-sample cell".
    Uses the trials whose daily P&L was kept (all of them up to PBO_TRIALS)."""
    from scipy.stats import norm
    from backend.app.core.cpcv import cpcv
    from backend.app.core.multitest import bh, by, holm, stepm
    from backend.app.core.timeseries import long_run_sd
    kept = [r for r in rows if r.get("_daily") is not None]
    if len(kept) < 2:
        return None
    pnl = np.column_stack([r["_daily"] for r in kept]).astype(float)
    t = pnl.shape[0]
    if t < 30:
        return None
    sds = np.array([long_run_sd(pnl[:, j]) for j in range(pnl.shape[1])])
    tstat = np.where(sds > 0, pnl.mean(axis=0) / np.where(sds > 0, sds, 1.0) * math.sqrt(t), 0.0)
    p = norm.sf(tstat)
    adj = {"holm": holm(p), "bh": bh(p), "by": by(p)}
    sm = stepm(pnl, alpha=alpha, reps=reps)
    label = lambda j: {"params": kept[j]["params"], "t": round(float(tstat[j]), 2), "p": float(f"{p[j]:.3g}")}
    survivors = sorted(sm["rejected"], key=lambda j: -tstat[j]) if sm else []
    try:
        cv = cpcv(pnl, n_groups=6, k_test=2, dpy=days_per_year)
        cv.pop("path_series", None)
        cv["chosen_share"] = sorted(({"params": kept[j]["params"], "share": round(v, 3)}
                                     for j, v in cv["chosen_share"].items()), key=lambda x: -x["share"])[:5]
    except ValueError:
        cv = None
    return {"tested": int(pnl.shape[1]), "days": int(t), "alpha": alpha,
            "raw_significant": int(np.sum(p < alpha)),
            **{f"{k}_significant": int(np.sum(np.array(v) < alpha)) for k, v in adj.items()},
            "best": label(int(np.argmax(tstat))),
            "best_adjusted_p": {k: float(f"{v[int(np.argmax(tstat))]:.3g}") for k, v in adj.items()},
            "stepm": None if sm is None else {"survivors": len(survivors), "steps": sm["steps"],
                                              "critical": sm["critical"], "top": [label(j) for j in survivors[:10]]},
            "cpcv": cv}


def deflate(rows: List[Dict[str, Any]], trials: List[Dict[str, Any]], n_eff: Optional[float] = None,
            key: str = "metrics", sr0_ann: Optional[float] = None) -> None:
    """Add dsr_pct to each row: Deflated Sharpe of its in-sample run against all trials (per-period Sharpes).
    sr0_ann: the search's expected best annual Sharpe under no edge (effective_trials), used as the hurdle."""
    per_period = lambda m: m["sharpe_ratio"] / math.sqrt(m["periods_per_year"]) if m and m.get("periods_per_year") else None
    trial_srs = [per_period(m) for m in trials]
    for r in rows:
        m = r.get(key)
        sr0 = sr0_ann / math.sqrt(m["periods_per_year"]) if sr0_ann is not None and m and m.get("periods_per_year") else None
        d = None if not m else deflated_sharpe(per_period(m), trial_srs, m["n_returns"], m["returns_skew"],
                                               m["returns_kurtosis"], n_eff, sr0)
        r["dsr_pct"] = None if d is None else round(d * 100.0, 2)


# ---------------------------------------------------------------- walk-forward
def make_windows(times: pd.Series, cfg: WalkForwardConfig) -> List[Dict[str, Any]]:
    """Calendar windows converted to bar indices: IS [is_start, is_end), OOS [is_end, oos_end)."""
    t0, t_last = times.iloc[0], times.iloc[-1]
    is_len, oos_len = pd.Timedelta(days=cfg.is_days), pd.Timedelta(days=cfg.oos_days)
    windows = []
    k = 0
    while True:
        is_end_t = t0 + is_len + k * oos_len
        if is_end_t >= t_last:
            break
        is_start_t = t0 if cfg.anchored else is_end_t - is_len
        oos_end_t = min(is_end_t + oos_len, t_last + pd.Timedelta(seconds=1))
        if oos_end_t - is_end_t < oos_len / 3:
            break  # a stub final OOS window would distort the per-run statistics
        idx = times.searchsorted([is_start_t, is_end_t, oos_end_t])
        if idx[1] - idx[0] > 0 and idx[2] - idx[1] > 0:
            windows.append({"run": len(windows) + 1, "is": (int(idx[0]), int(idx[1])), "oos": (int(idx[1]), int(idx[2])),
                            "is_start": str(is_start_t.date()), "is_end": str(is_end_t.date()),
                            "oos_end": str(oos_end_t.date())})
        k += 1
    return windows


def _wf_runs(pool, combos, windows, cfg: WalkForwardConfig, capital: float, cache: Dict) -> List[Dict[str, Any]]:
    """IS search on every window, then the best combination traded on the window's OOS, capital carried over.
    cache: (is_lo, is_hi, combination index) -> IS result, shared by the cells of a Walk-Forward Matrix."""
    # 1) every combination on every IS window not done yet; grouped by combination so each worker
    #    computes a combination's full-history signals once
    todo = [(w["is"][0], w["is"][1], j) for j in range(len(combos)) for w in windows
            if (w["is"][0], w["is"][1], j) not in cache]
    flat = list(pool.map(_evaluate, [(lo, hi, combos[j], None) for lo, hi, j in todo], chunksize=max(1, len(windows))))
    if todo:
        _require_success(flat)
    cache.update(zip(todo, flat))
    # 2) best IS combination per window, then its OOS run (sequential: capital carries over)
    runs = []
    for w in windows:
        best = _best([cache[(w["is"][0], w["is"][1], j)] for j in range(len(combos))], cfg.fitness, cfg.min_is_trades)
        run = {**{k: w[k] for k in ("run", "is_start", "is_end", "oos_end")}, "best": best}
        runs.append(run)
        if best is None or capital <= 0:  # nothing qualified, or the account is gone
            run["oos"] = None
            continue
        res = pool.submit(_evaluate, (w["oos"][0], w["oos"][1], best["params"], capital)).result()
        run["oos"] = res
        run["oos_start_capital"] = capital
        if "metrics" in res:
            capital = res["metrics"]["final_capital"]
    return runs


def walk_forward_matrix(dataset, code: str, settings: StrategySettings, ranges, cfg: WalkForwardConfig,
                        runs_list=(4, 6, 8, 10), oos_list=(10, 15, 20, 25, 30),
                        workers: Optional[int] = None) -> Dict[str, Any]:
    """Walk-Forward Matrix (Pardo 2008): one rolling walk-forward per (number of OOS runs, OOS %)
    over the same span. A cell passes when every robustness criterion passes. Robust = some 3 x 3 block of
    neighbouring cells has >= 7 passes; the block's centre is the setting to re-optimize with (not the best cell,
    which would overfit the walk-forward settings themselves)."""
    check_fitness(cfg.fitness)
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    combos = build_grid(ranges, fn.parameters)
    df = load_dataset(*dataset)
    total_days = (df["dt"].iloc[-1] - df["dt"].iloc[0]).total_seconds() / 86400
    n_windows = 0
    for n_runs in runs_list:
        for pct in oos_list:
            is_d, oos_d = wfm_windows(total_days, n_runs, pct)
            n_windows += len(make_windows(df["dt"], WalkForwardConfig(is_days=is_d, oos_days=oos_d, anchored=False)))
    work = len(combos) * n_windows
    if work > MAX_MATRIX_BACKTESTS:
        raise ValueError(f"Walk-forward matrix needs {work:,} backtests ({len(combos):,} combinations x {n_windows} "
                         f"in-sample windows), above the limit of {MAX_MATRIX_BACKTESTS:,}. Widen the parameter steps "
                         f"(aim for <= {MAX_MATRIX_BACKTESTS // max(n_windows, 1):,} combinations) or use fewer rows/columns.")
    cells, cache = [], {}
    passed = np.zeros((len(runs_list), len(oos_list)), dtype=bool)
    with _pool(dataset, code, settings.to_dict(), workers) as pool:
        for a, n_runs in enumerate(runs_list):
            for b, pct in enumerate(oos_list):
                is_d, oos_d = wfm_windows(total_days, n_runs, pct)
                c = WalkForwardConfig(is_days=is_d, oos_days=oos_d, anchored=False, fitness=cfg.fitness,
                                      min_is_trades=cfg.min_is_trades, criteria=cfg.criteria)
                windows = make_windows(df["dt"], c)
                cell = {"runs": n_runs, "oos_pct": pct, "is_days": is_d, "oos_days": oos_d, "windows": len(windows)}
                summary = _summarize(_wf_runs(pool, combos, windows, c, settings.initial_capital, cache), c,
                                     settings.initial_capital, len(combos)) if windows else None
                if summary and "checks" in summary:
                    passed[a, b] = summary["passed"]
                    cell.update({k: summary.get(k) for k in ("oos_net_profit", "oos_return_pct", "wfe_pct", "passed")})
                    cell["failed_checks"] = [ch["name"] for ch in summary["checks"] if not ch["pass"]] or (
                        [summary["message"]] if summary.get("message") else [])
                else:
                    cell.update({"passed": False, "failed_checks": ["no completed run"]})
                cells.append(cell)
    block = matrix_block(passed)
    rec = None
    if block["centre"] is not None:
        i, j = block["centre"]
        rec = {"runs": runs_list[i], "oos_pct": oos_list[j]}
    registry = trial_registry.record(code, dataset, "walk-forward matrix", len(combos) * len(cells), effective=len(cells))
    return {"runs_list": list(runs_list), "oos_list": list(oos_list), "cells": cells, "combinations": len(combos),
            **block, "recommended": rec, "passed": bool(block["robust"] and block["passed_cells_pct"] >= 50.0),
            "trials_registry": registry}


def walk_forward(dataset, code: str, settings: StrategySettings, ranges, cfg: WalkForwardConfig,
                 workers: Optional[int] = None) -> Dict[str, Any]:
    check_fitness(cfg.fitness)
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    combos = build_grid(ranges, fn.parameters)
    df = load_dataset(*dataset)
    windows = make_windows(df["dt"], cfg)
    if not windows:
        raise ValueError("Not enough data for one in-sample + out-of-sample window")

    with _pool(dataset, code, settings.to_dict(), workers) as pool:
        runs = _wf_runs(pool, combos, windows, cfg, settings.initial_capital, {})

    out = _summarize(runs, cfg, settings.initial_capital, len(combos))
    out["trials_registry"] = trial_registry.record(code, dataset, "walk-forward", len(combos))
    return out


def _summarize(runs, cfg: WalkForwardConfig, initial_capital: float, n_combos: int) -> Dict[str, Any]:
    done = [r for r in runs if r.get("oos") and "metrics" in r["oos"]]
    table = []
    for r in runs:
        row = {"run": r["run"], "is_start": r["is_start"], "is_end": r["is_end"], "oos_end": r["oos_end"]}
        if r["best"]:
            row["params"] = r["best"]["params"]
            row["is"] = r["best"]["metrics"]
        if r.get("oos") and "metrics" in r["oos"]:
            row["oos"] = r["oos"]["metrics"]
        table.append(row)

    if not done:
        return {"runs": table, "combinations": n_combos, "passed": False,
                "checks": [], "message": "No window produced a valid in-sample result (check min trades)."}

    # a window where no combination qualified does not trade: it earned 0 and counts as not profitable, otherwise
    # skipping the hard windows would flatter every OOS statistic (survivorship)
    oos_np = np.array([r["oos"]["metrics"]["net_profit"] for r in done] + [0.0] * (len(runs) - len(done)))
    # A window without losing trades has an undefined PF; cap it at 10 so one window cannot dominate the mean.
    # A window without any trade has no PF at all and stays out of the mean.
    oos_pf = np.array([10.0 if m["profit_factor"] is None else min(m["profit_factor"], 10.0)
                       for m in (r["oos"]["metrics"] for r in done) if m["total_trades"]] or [0.0])
    oos_trades = np.array([r["oos"]["metrics"]["total_trades"] for r in done] + [0] * (len(runs) - len(done)))
    oos_dd = np.array([r["oos"]["metrics"]["max_drawdown_pct"] for r in done])
    # Walk-forward efficiency (Pardo): annualized OOS return vs annualized IS return. Returns, not dollars: IS runs
    # start from the initial capital while OOS capital compounds, so dollar profits are not comparable.
    # Each window is annualised by its own calendar length: the last OOS window can be shorter than oos_days.
    span = lambda a, b: max(1, (pd.Timestamp(b) - pd.Timestamp(a)).days)
    oos_annual = np.mean([r["oos"]["metrics"]["net_profit"] / r["oos_start_capital"] * 365.0 / span(r["is_end"], r["oos_end"])
                          for r in done] + [0.0] * (len(runs) - len(done)))
    is_annual = np.mean([r["best"]["metrics"]["net_profit"] / initial_capital * 365.0 /
                         max(1, (pd.Timestamp(r["is_end"]) - pd.Timestamp(r["is_start"])).days) for r in done])
    wfe = oos_annual / is_annual * 100.0 if is_annual > 0 else 0.0
    total = oos_np.sum()
    single_share = oos_np.max() / total * 100.0 if total > 0 else 100.0

    c = cfg.criteria
    checks = []

    def check(name, enabled_value, actual, ok):
        if enabled_value is not None:
            checks.append({"name": name, "threshold": enabled_value, "actual": round(float(actual), 2), "pass": bool(ok)})

    check("Avg OOS net profit >", c.min_avg_oos_net_profit, oos_np.mean(), oos_np.mean() > (c.min_avg_oos_net_profit or 0))
    check("Avg OOS profit factor (each capped at 10) ≥", c.min_avg_oos_profit_factor, oos_pf.mean(), oos_pf.mean() >= (c.min_avg_oos_profit_factor or 0))
    check("Profitable OOS runs % ≥", c.min_profitable_runs_pct, np.mean(oos_np > 0) * 100, np.mean(oos_np > 0) * 100 >= (c.min_profitable_runs_pct or 0))
    check("Largest single run % of total profit ≤", c.max_single_run_profit_pct, single_share, total > 0 and single_share <= c.max_single_run_profit_pct)
    check("Min trades in every OOS run ≥", c.min_trades_per_oos_run, oos_trades.min(), oos_trades.min() >= (c.min_trades_per_oos_run or 0))
    check("Walk-forward efficiency % ≥", c.min_wfe_pct, wfe, wfe >= (c.min_wfe_pct or 0))
    check("Worst OOS drawdown % ≤", c.max_oos_drawdown_pct, oos_dd.max(), oos_dd.max() <= c.max_oos_drawdown_pct)

    # Parameter stability: how often each value was selected across runs.
    stability: Dict[str, Dict[str, int]] = {}
    for r in done:
        for k, v in r["best"]["params"].items():
            stability.setdefault(k, {}).setdefault(str(v), 0)
            stability[k][str(v)] += 1
    stability = {k: v for k, v in stability.items() if len(v) > 1 or len(done) == 1}

    # Is the out-of-sample Sharpe falling from window to window? A slope needs a handful of points.
    srs = np.array([r["oos"]["metrics"].get("sharpe_ratio") or 0.0 for r in done])
    trend = None
    if len(srs) >= 4:
        x = np.arange(len(srs)) - (len(srs) - 1) / 2.0
        slope = float(x @ srs / (x @ x))
        res = srs - srs.mean() - slope * x
        se = math.sqrt(float(res @ res) / (len(srs) - 2) / float(x @ x))
        trend = {"slope_per_window": round(slope, 4), "t": round(slope / se, 2) if se > 0 else None, "windows": len(srs)}

    equity = [pt for r in done for pt in r["oos"].get("equity", [])]
    final = done[-1]["oos"]["metrics"]["final_capital"]
    return {
        "runs": table,
        "combinations": n_combos,
        "completed_runs": len(done),
        "skipped_runs": len(runs) - len(done),
        "oos_net_profit": round(float(total), 2),
        "oos_return_pct": round((final / initial_capital - 1.0) * 100.0, 2),
        "wfe_pct": round(float(wfe), 2),
        "checks": checks,
        "passed": all(ch["pass"] for ch in checks),
        "parameter_stability": stability,
        "oos_sharpe_trend": trend,
        "oos_equity": equity,
    }


# ---------------------------------------------------------------- sensitivity
def neighborhood(defaults: Dict[str, Any], steps: Dict[str, float], n: int = 2) -> List[Dict[str, Any]]:
    """Vary one parameter at a time by -n..+n steps around its current value. Values that cross zero or land on it
    are skipped (a period of 0 or a -80 level turned positive is a different rule, not a neighbour); a parameter
    whose default is 0 keeps every value."""
    combos = []
    for name, step in steps.items():
        if name not in defaults:
            raise ValueError(f"Unknown parameter '{name}'; strategy parameters are {list(defaults)}")
        cast = int if isinstance(defaults[name], int) else float
        for k in range(-n, n + 1):
            value = cast(round(defaults[name] + k * step, 10))
            if defaults[name] == 0 or value * defaults[name] > 0:
                combos.append(dict(defaults, **{name: value, "_varied": name}))
    return combos


def sensitivity(dataset, code: str, settings: StrategySettings, steps: Dict[str, float], n: int = 2,
                workers: Optional[int] = None) -> Dict[str, Any]:
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    combos = neighborhood(fn.parameters, steps, n)
    bars = len(load_dataset(*dataset))
    tasks = [(0, bars, {k: v for k, v in c.items() if k != "_varied"}, None) for c in combos]
    with _pool(dataset, code, settings.to_dict(), workers) as pool:
        results = list(pool.map(_evaluate, tasks))
    by_param: Dict[str, List[Dict[str, Any]]] = {}
    for combo, res in zip(combos, results):
        name = combo["_varied"]
        m = res.get("metrics", {})
        by_param.setdefault(name, []).append({
            "value": combo[name], "is_current": combo[name] == fn.parameters[name], "error": res.get("error"),
            **{k: m.get(k) for k in ("net_profit", "profit_factor", "total_trades", "max_drawdown_pct", "sharpe_ratio")}})
    neighbors = [r for rows in by_param.values() for r in rows if not r["is_current"] and r["net_profit"] is not None]
    profitable = 100.0 * sum(r["net_profit"] > 0 for r in neighbors) / len(neighbors) if neighbors else 0.0
    # Plateau vs peak (Build Alpha style): the neighbours' median and lower quartile must also make money, and
    # the current value should not stand far above them
    nets = np.array([r["net_profit"] for r in neighbors], dtype=float)
    cur = next((r["net_profit"] for rows in by_param.values() for r in rows if r["is_current"]), None)
    registry = trial_registry.record(code, dataset, "sensitivity", len(combos))
    return {"current": fn.parameters, "parameters": by_param, "profitable_neighbors_pct": round(profitable, 2),
            "trials_registry": registry,
            "neighbors_median_net": round(float(np.median(nets)), 2) if len(nets) else None,
            "neighbors_p25_net": round(float(np.percentile(nets, 25)), 2) if len(nets) else None,
            "current_net": cur}


def execution_stress(df: pd.DataFrame, signal_fn, settings: StrategySettings, intrabar=None) -> List[Dict[str, Any]]:
    """Same signals under harsher execution: more slippage, more commission, one bar of latency."""
    signals = signal_fn(df.copy())
    base = settings.to_dict()
    delayed = signals.copy()  # copy keeps exits() levels attached
    delayed[1:], delayed[0] = signals[:-1], 0.0
    if getattr(signals, "fills", None) is not None:  # explicit fills: one bar late at that bar's open
        delayed.fills = [(b + 1, p, float(df["open"].iloc[b + 1]), r) for b, p, x, r in signals.fills if b + 1 < len(df)]
    scenarios = [
        ("baseline", base, signals),
        ("slippage x2", dict(base, slippage_value=base["slippage_value"] * 2), signals),
        ("slippage x3", dict(base, slippage_value=base["slippage_value"] * 3), signals),
        ("commission x2", dict(base, commission_value=base["commission_value"] * 2), signals),
        ("signal delay +1 bar", base, delayed),
    ]
    rows = []
    for name, s, sig in scenarios:
        m = StrategyEngine(StrategySettings(**s)).run(df, sig, intrabar)["metrics"]
        rows.append({"scenario": name, **{k: m.get(k) for k in (
            "net_profit", "profit_factor", "total_trades", "max_drawdown_pct", "sharpe_ratio")}})
    return rows


# ---------------------------------------------------------------- news-day filter search
NEWS_EVENTS = ("fomc", "cpi", "nonfarm_payrolls", "ppi", "fed_minutes", "jobless_claims", "retail_sales", "gdp",
               "ism", "jolts", "consumer_confidence", "consumer_sentiment")
MAX_NEWS_EVENTS = 12  # 2^12 = 4096 subsets


def _trade_stats(pnls: List[float]) -> Dict[str, Any]:
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    return {"trades": len(pnls), "net_profit": round(sum(pnls), 2),
            "win_rate_pct": round(len(wins) / len(pnls) * 100, 2) if pnls else None,
            "avg_trade": round(sum(pnls) / len(pnls), 2) if pnls else None,
            "profit_factor": round(sum(wins) / -sum(losses), 3) if losses else None}


def news_search(dataset, code: str, settings: StrategySettings, events=NEWS_EVENTS, fitness: str = "net_profit",
                min_trades: int = 30, holdout_pct: float = 30.0, workers: Optional[int] = None) -> Dict[str, Any]:
    """Which release days hurt this strategy?
    1. Attribution: the baseline's trades grouped by the release days they were entered on.
    2. Search: every subset of `events` is excluded in turn (no trading on those days) and re-run on the
       in-sample part; the best subsets are then checked on the holdout they were never ranked on."""
    from backend.app.data.loader import event_days

    events = [e for e in dict.fromkeys(events) if e in NEWS_EVENTS]
    if not events or len(events) > MAX_NEWS_EVENTS:
        raise ValueError(f"Pick 1..{MAX_NEWS_EVENTS} events from {NEWS_EVENTS}")
    check_fitness(fitness)
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    params = fn.parameters
    df = load_dataset(*dataset)
    n = len(df)
    split = n - int(round(n * holdout_pct / 100.0)) if holdout_pct else n
    base = dict(settings.to_dict(), skip_event_days="")

    # 1. attribution on the full baseline (entry trade date -> which releases happened that day)
    out = StrategyEngine(StrategySettings(**base)).run(df, _signals_of(fn, df), bar_paths(dataset, df, base))
    day_of = dict(zip(df["unix_time"].tolist(), df["trade_day"].tolist()))
    closed = [t for t in out["trades"] if not t["open"]]
    tagged = [(day_of.get(t["entry_unix"]), t["pnl"]) for t in closed]
    by_event, any_event = [], set()
    for e in events:
        days = event_days(e)
        any_event |= days
        by_event.append({"event": e, **_trade_stats([p for d, p in tagged if d in days])})
    by_event.append({"event": "(no listed release)", **_trade_stats([p for d, p in tagged if d not in any_event])})
    by_event.append({"event": "(all trades)", **_trade_stats([p for _, p in tagged])})

    # 2. exhaustive subset search, ranked in-sample
    subsets = [tuple(e for k, e in enumerate(events) if mask >> k & 1) for mask in range(2 ** len(events))]
    with _pool(dataset, code, base, workers) as pool:
        keep = set(range(len(subsets))) if len(subsets) <= PBO_TRIALS else \
            set(np.random.default_rng(1).choice(len(subsets), size=PBO_TRIALS, replace=False).tolist()) | {0}
        flat = list(pool.map(_evaluate, [(0, split, params, None, {"skip_event_days": ",".join(sub), "_daily": k in keep})
                                         for k, sub in enumerate(subsets)], chunksize=8))
        _require_success(flat)
        sampled = [r["daily"] for r in flat if "daily" in r]  # flat[0] (the empty subset) is always sampled
        pbo, eff, spa, ras = _overfit_stats(sampled, len(subsets), 0 if "daily" in flat[0] else None, "trade every day",
                                            days_per_year=_dpy(df))
        rows = [{"skip": list(sub), "metrics": r["metrics"],
                 "qualified": (r["metrics"]["total_trades"] or 0) >= min_trades}
                for sub, r in zip(subsets, flat) if "metrics" in r]
        baseline = next(r for r in rows if not r["skip"])
        rows.sort(key=lambda r: (r["qualified"], fitness_value(r["metrics"], fitness)), reverse=True)
        shown = rows[:50]
        if baseline not in shown:
            shown.append(baseline)
        if split < n:
            for row, r in zip(shown, pool.map(_evaluate, [(split, n, params, None, {"skip_event_days": ",".join(x["skip"])})
                                                           for x in shown])):
                row["holdout"] = r.get("metrics")
    deflate(shown, [r["metrics"] for r in rows], eff["n_eff"] if eff else None, sr0_ann=eff["sr0_ann"] if eff else None)
    registry = _register(code, dataset, "news", len(rows), rows[:1], [r["metrics"] for r in rows], eff)
    rank = {id(r): k + 1 for k, r in enumerate(rows)}
    for r in shown:
        r["rank"] = rank[id(r)]
    return {"fitness": fitness, "events": events, "subsets": len(subsets), "attribution": by_event,
            "results": shown, "baseline": baseline, "min_trades": min_trades, "pbo": pbo, "effective_trials": eff, "spa": spa, "ras": ras,
            "trials_registry": registry, "in_sample_bars": split, "holdout_bars": n - split,
            "holdout_start": str(df["dt"].iloc[split]) if split < n else None}


# ---------------------------------------------------------------- stop / target grid
MAX_ST_CELLS = 400


def stop_target_grid(dataset, code: str, settings: StrategySettings, stops: List[float], targets: List[float],
                     holdout_pct: float = 30.0, workers: Optional[int] = None) -> Dict[str, Any]:
    """Same entries, every (stop loss, take profit) pair from Properties (units follow stop_basis; 0 = off).
    Measured on the first (100 - holdout_pct)% of bars, and on the holdout it was never chosen on."""
    stops, targets = sorted(set(map(float, stops))), sorted(set(map(float, targets)))
    if not stops or not targets or len(stops) * len(targets) > MAX_ST_CELLS:
        raise ValueError(f"Need 1..{MAX_ST_CELLS} stop x target cells (got {len(stops)} x {len(targets)})")
    if min(stops + targets) < 0:
        raise ValueError("Stops and targets must be >= 0 (0 = off)")
    fn, error = compile_strategy(code)
    if error:
        raise ValueError(error)
    df = load_dataset(*dataset)
    probe = _signals_of(fn, df)
    if getattr(probe, "fills", None) is not None:
        raise ValueError("This strategy places its own orders with fill(), so stop loss / take profit levels cannot "
                         "be swept. Sweep its exit parameters with Grid optimization instead.")
    n = len(df)
    split = n - int(round(n * holdout_pct / 100.0)) if holdout_pct else n
    if split < 2:
        raise ValueError("Holdout leaves no in-sample data")
    pairs = [(sl, tp) for sl in stops for tp in targets]
    # exits() in the code is replaced by each swept pair (applying a cell writes it back into exits())
    over = lambda sl, tp: {"stop_loss_pct": sl, "take_profit_pct": tp, "trailing_stop_pct": 0.0, "ignore_code_exits": True}
    with _pool(dataset, code, settings.to_dict(), workers) as pool:
        ins = list(pool.map(_evaluate, [(0, split, fn.parameters, None, {**over(*p), "_daily": True}) for p in pairs],
                            chunksize=4))
        _require_success(ins)
        hold = list(pool.map(_evaluate, [(split, n, fn.parameters, None, over(*p)) for p in pairs], chunksize=4)) \
            if split < n else [{}] * len(pairs)
    cells = [{"stop": sl, "target": tp, "metrics": a.get("metrics"), "holdout": b.get("metrics"), "error": a.get("error")}
             for (sl, tp), a, b in zip(pairs, ins, hold)]
    traded = [(p, a) for p, a in zip(pairs, ins) if "daily" in a]
    base = next((k for k, ((sl, tp), _) in enumerate(traded) if sl == 0 and tp == 0), None)
    pbo, eff, spa, ras = _overfit_stats([a["daily"] for _, a in traded], len(cells), base,
                                   "no stop, no target" if base is not None else "", days_per_year=_dpy(df))
    deflate(cells, [c["metrics"] for c in cells if c["metrics"]], eff["n_eff"] if eff else None, sr0_ann=eff["sr0_ann"] if eff else None)
    ranked = sorted((c for c in cells if c["metrics"]), key=lambda c: c["metrics"]["net_profit"], reverse=True)
    registry = _register(code, dataset, "stop/target", len(cells), ranked[:1], [c["metrics"] for c in cells if c["metrics"]], eff)
    return {"basis": settings.stop_basis, "stops": stops, "targets": targets, "cells": cells, "pbo": pbo,
            "effective_trials": eff, "spa": spa, "ras": ras, "trials_registry": registry,
            "in_sample_bars": split, "holdout_bars": n - split,
            "holdout_start": str(df["dt"].iloc[split]) if split < n else None}
