"""Monte Carlo robustness tests.

Two families:
- Trade resampling (shuffle / bootstrap): same trades, different order -> drawdown & ruin risk.
- Synthetic markets (the "resources/Backtest method" notebooks): random walk, normal random walk,
  Brownian motion, geometric Brownian motion, block bootstrap. The strategy is re-run on
  each synthetic path; if random markets produce a Sharpe as good as the real one, the
  edge is suspect (p-value).
"""
import copy
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.core.garch import fit_gjr, simulate_fhs
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings

TRADE_METHODS = ("trade_shuffle", "trade_bootstrap")
PRICE_METHODS = ("random_walk", "normal_random_walk", "brownian", "gbm", "block_bootstrap", "garch_fhs")
METHODS = TRADE_METHODS + PRICE_METHODS
PERCENTILES = (5, 25, 50, 75, 95)
FAN_POINTS = 300
PARALLEL_MIN_WORK = 3_000_000  # simulations x bars above which synthetic markets run in worker processes


# ---------------------------------------------------------------- synthetic closes
def synthetic_closes(method: str, closes: np.ndarray, rng: np.random.Generator,
                     block_size: int = 24) -> np.ndarray:
    """Generate one synthetic close path with the same length and start price as `closes`,
    calibrated on the real series."""
    n = len(closes)
    s0 = closes[0]
    diffs = np.diff(closes)
    log_r = np.diff(np.log(closes))
    steps = n - 1

    if method == "random_walk":
        # Notebook 1: +/-1 steps with p=0.5. The step is the root-mean-square move, so the walk has the real
        # volatility (the mean absolute move is smaller on fat-tailed bars and understates it).
        path = s0 + np.cumsum(rng.choice([-1.0, 1.0], size=steps) * np.sqrt(np.mean(diffs ** 2)))
    elif method == "normal_random_walk":
        # Notebook 2: additive N(mu, sigma) moves, with the real drift.
        path = s0 + np.cumsum(rng.normal(diffs.mean(), diffs.std(), size=steps))
    elif method == "brownian":
        # Notebook 3: driftless Wiener process, dW = sqrt(dt) * Z with dt = 1 bar.
        path = s0 + np.cumsum(diffs.std() * rng.standard_normal(steps))
    elif method == "gbm":
        # Notebook 4: S_{t+dt} = S_t * exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z), dt = 1 bar.
        sigma = log_r.std()
        mu = log_r.mean() + 0.5 * sigma ** 2  # arithmetic drift that reproduces the real log drift
        path = s0 * np.exp(np.cumsum((mu - 0.5 * sigma ** 2) + sigma * rng.standard_normal(steps)))
    elif method == "block_bootstrap":
        # Resample blocks of real log returns: keeps fat tails and volatility clustering.
        b = max(1, min(block_size, steps))
        starts = rng.integers(0, steps - b + 1, size=steps // b + 1)
        sampled = np.concatenate([log_r[s:s + b] for s in starts])[:steps]
        path = s0 * np.exp(np.cumsum(sampled))
    elif method == "garch_fhs":
        # GJR-GARCH(1,1) fitted by QMLE on the log returns, driven by resampled standardised residuals (filtered
        # historical simulation, Barone-Adesi et al. 1999): real tails and real volatility clustering.
        sampled = simulate_fhs(_garch_fit(closes), steps, rng)
        path = s0 * np.exp(np.cumsum(sampled))
    else:
        raise ValueError(f"Unknown synthetic method: {method}")

    # Additive models can cross zero; floor them so returns stay defined.
    return np.concatenate(([s0], np.maximum(path, s0 * 1e-3)))


_GARCH_CACHE: Dict[Any, Dict[str, Any]] = {}


def _garch_fit(closes: np.ndarray) -> Dict[str, Any]:
    """One fit per price series (every simulation path reuses it)."""
    key = (len(closes), hash(np.asarray(closes, dtype=float).tobytes()))
    if key not in _GARCH_CACHE:
        if len(_GARCH_CACHE) > 4:
            _GARCH_CACHE.clear()
        _GARCH_CACHE[key] = fit_gjr(np.diff(np.log(closes)))
    return _GARCH_CACHE[key]


def synthetic_ohlcv(df: pd.DataFrame, closes: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Wrap synthetic closes in OHLCV bars, borrowing real wick and volume shapes."""
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    body_top, body_bot = np.maximum(o, c), np.minimum(o, c)
    up_wick = np.maximum(h / np.where(body_top == 0, 1, body_top) - 1.0, 0.0)
    dn_wick = np.maximum(1.0 - lo / np.where(body_bot == 0, 1, body_bot), 0.0)

    n = len(closes)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    idx = rng.integers(0, len(df), size=n)
    highs = np.maximum(opens, closes) * (1.0 + up_wick[idx])
    lows = np.minimum(opens, closes) * (1.0 - np.minimum(dn_wick[idx], 0.99))

    out = df.drop(columns=[c for c in ("open", "high", "low", "close", "volume") if c in df.columns]).copy()
    out["open"], out["high"], out["low"], out["close"] = opens, highs, lows, closes
    out["volume"] = df["volume"].to_numpy(float)[idx] if "volume" in df.columns else 0.0
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- does the model look like the market?
FIT_PATHS = 20
FIT_LIMITS = {"ks": 0.05, "tail": (0.67, 1.5), "acf": 0.10}


def _acf_abs(r: np.ndarray) -> float:
    a = np.abs(r)
    if len(a) < 3 or a.std() == 0:
        return 0.0
    return float(np.corrcoef(a[1:], a[:-1])[0, 1])


def model_fit(method: str, closes: np.ndarray, seed: int = 0, block_size: int = 24) -> Dict[str, Any]:
    """Compare the bar returns of a synthetic market with the real ones: distribution (KS gap, P-P curve), tail size
    (99.9% of |return|) and volatility clustering (lag-1 autocorrelation of |return|). Uses its own random stream,
    so it never changes the simulation results. The limits are this app's rule of thumb, not a published standard."""
    rng = np.random.default_rng(seed + 1)
    real = np.diff(closes) / closes[:-1]
    paths = [synthetic_closes(method, closes, rng, block_size) for _ in range(FIT_PATHS)]
    rets = [np.diff(p) / p[:-1] for p in paths]
    pooled = np.sort(np.concatenate(rets))
    ordered = np.sort(real)
    grid = np.unique(np.concatenate((np.quantile(ordered, np.linspace(0, 1, 101)), np.quantile(pooled, np.linspace(0, 1, 101)))))
    f_real = np.searchsorted(ordered, grid, side="right") / len(ordered)
    f_model = np.searchsorted(pooled, grid, side="right") / len(pooled)
    ks = float(np.abs(f_real - f_model).max())
    tail = float(np.quantile(np.abs(pooled), 0.999) / max(np.quantile(np.abs(real), 0.999), 1e-300))
    acf_real, acf_model = _acf_abs(real), float(np.mean([_acf_abs(r) for r in rets]))
    failed = []
    if ks > FIT_LIMITS["ks"]:
        failed.append("return distribution")
    if np.quantile(np.abs(real), 0.999) > 0 and not FIT_LIMITS["tail"][0] <= tail <= FIT_LIMITS["tail"][1]:
        failed.append("tail size")
    if abs(acf_model - acf_real) > FIT_LIMITS["acf"]:
        failed.append("volatility clustering")
    keep = np.unique(np.linspace(0, len(grid) - 1, min(len(grid), 101)).astype(int))
    return {"paths": FIT_PATHS, "fits": not failed, "failed": failed, "ks": round(ks, 4), "tail_ratio": round(tail, 3),
            "acf_abs_real": round(acf_real, 3), "acf_abs_model": round(acf_model, 3),
            "pp": {"real": np.round(f_real[keep], 4).tolist(), "model": np.round(f_model[keep], 4).tolist()}}


# ---------------------------------------------------------------- statistics helpers
def _max_dd_pct(equity: np.ndarray) -> float:
    peaks = np.maximum.accumulate(equity)
    return float(((peaks - equity) / np.where(peaks == 0, 1.0, peaks)).max() * 100.0)


def _pct(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {f"p{p}": round(float(np.percentile(arr, p)), 3) for p in PERCENTILES}


def _stop_rule(dds: List[float], real_dd: float, mult: float = 1.5) -> Optional[Dict[str, Any]]:
    """Live stop level. A common desk rule stops an algorithm when its live MDD reaches 150% of the backtest MDD; the
    simulated MDDs of the same trades say how often that rule would stop a strategy that still works (false alarm).
    When that is above 5%, the Monte Carlo 95th percentile is the better stop."""
    if not dds or real_dd <= 0:
        return None
    arr = np.asarray(dds, dtype=float)
    stop = round(real_dd * mult, 3)
    fa = float(np.mean(arr > stop) * 100.0)
    p95 = round(float(np.percentile(arr, 95)), 3)
    return {"backtest_mdd_pct": round(real_dd, 3), "multiple": mult, "stop_at_pct": stop,
            "false_alarm_pct": round(fa, 2), "mc_p95_pct": p95, "advice": "mc_p95" if fa > 5.0 else "multiple",
            "recommended_stop_pct": max(stop, p95) if fa > 5.0 else stop}


def _dd_hist(dds: List[float], real: float, bins: int = 30) -> Dict[str, Any]:
    """Distribution of max drawdown % across simulations, with where the real run falls in it."""
    arr = np.asarray(dds, dtype=float)
    counts, edges = np.histogram(arr, bins=bins)
    return {"edges": np.round(edges, 3).tolist(), "counts": counts.tolist(), "real": round(float(real), 3),
            "pct_worse_than_real": round(float(np.mean(arr > real) * 100.0), 2)}


def _fan_cols(sub: np.ndarray, cols: np.ndarray) -> Dict[str, Any]:
    """_fan for paths already reduced to the fan columns."""
    return {
        "x": cols.tolist(),
        "bands": {f"p{p}": np.round(np.percentile(sub, p, axis=0), 2).tolist() for p in PERCENTILES},
        "samples": np.round(sub[: min(10, len(sub))], 2).tolist(),
    }


def _fan(paths: np.ndarray) -> Dict[str, Any]:
    """Percentile bands over time, downsampled to at most FAN_POINTS steps."""
    steps = paths.shape[1]
    cols = np.unique(np.linspace(0, steps - 1, min(steps, FAN_POINTS)).astype(int))
    return _fan_cols(paths[:, cols], cols)


# ---------------------------------------------------------------- runners
def run_monte_carlo(
    df: pd.DataFrame,
    signal_fn: Callable[[pd.DataFrame], np.ndarray],
    settings: StrategySettings,
    method: str = "trade_shuffle",
    n_sims: int = 200,
    seed: int = 42,
    ruin_drawdown_pct: float = 50.0,
    block_size: int = 24,
    intrabar=None,
    parallel: Optional[Tuple] = None,
    edge_k: float = 1.0,
) -> Dict[str, Any]:
    """intrabar applies to the real-data base run only; synthetic paths have no finer bars.
    edge_k: share of the average trade kept in trade resampling (1 = the backtest as it is; see confidence.py)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method in PRICE_METHODS and df["close"].min() <= 0:
        raise ValueError("Synthetic markets are calibrated on returns, which do not exist with prices <= 0 "
                         "(a back-adjusted series). Use trade resampling or a file with real prices.")
    rng = np.random.default_rng(seed)
    engine = StrategyEngine(settings)
    base = engine.run(df, signal_fn(df.copy()), intrabar)
    real = base["metrics"]
    real_equity = base["equity"]

    if method in TRADE_METHODS:
        result = _trade_resampling(base, settings, method, n_sims, rng, ruin_drawdown_pct, edge_k)
    else:
        result = _synthetic_markets(df, signal_fn, engine, method, n_sims, rng, real, block_size, ruin_drawdown_pct,
                                    parallel)
        result["model_fit"] = model_fit(method, df["close"].to_numpy(float), seed, block_size)
        if method == "garch_fhs":
            g = _garch_fit(df["close"].to_numpy(float))
            result["garch"] = {k: (round(v, 8) if isinstance(v, float) else v) for k, v in g.items() if k not in ("z",)}

    result.update({
        "method": method,
        "n_sims": n_sims,
        "seed": seed,
        "real": {
            "total_return_pct": real["total_return_pct"],
            "max_drawdown_pct": real["max_drawdown_pct"],
            "sharpe_ratio": real["sharpe_ratio"],
            "total_trades": real["total_trades"],
        },
    })
    if method in PRICE_METHODS:
        cols = result["fan"]["x"]
        result["fan"]["real"] = np.round(real_equity[cols], 2).tolist()
    return result


def _trade_resampling(base: Dict[str, Any], settings: StrategySettings, method: str, n_sims: int,
                      rng: np.random.Generator, ruin_dd: float, edge_k: float = 1.0) -> Dict[str, Any]:
    """Resample closed trades. Percent-of-equity sizing compounds, so its trades are resampled as
    returns on equity; fixed/cash sizing is additive, so dollar P&L is resampled."""
    trades = [t for t in base["trades"] if not t["open"]]
    if len(trades) < 2:
        raise ValueError("Trade resampling needs at least 2 closed trades")
    capital = settings.initial_capital
    # returns on equity multiply only when trades follow each other; overlapping lots (pyramiding) are each sized on
    # the same equity, so their returns add. Then the dollar P&L is resampled instead (exact on the real order).
    timed = [t for t in trades if t.get("entry_unix") is not None and t.get("exit_unix") is not None]
    ordered = sorted(timed, key=lambda t: t["entry_unix"])
    overlap = any(b["entry_unix"] < a["exit_unix"] for a, b in zip(ordered, ordered[1:]))
    compounding = settings.order_size_type == "percent_of_equity" and not overlap
    key = "return_on_equity_pct" if compounding else "pnl"
    values = np.array([t[key] for t in trades], dtype=float)
    if compounding:
        values = values / 100.0
    real_values = values
    if edge_k < 1.0 and values.mean() > 0:  # same scatter, smaller average: the luck of the search is taken off
        values = values - values.mean() * (1.0 - edge_k)

    if method == "trade_shuffle":
        samples = np.array([rng.permutation(values) for _ in range(n_sims)])
    else:
        samples = rng.choice(values, size=(n_sims, len(values)), replace=True)

    def to_paths(x: np.ndarray) -> np.ndarray:
        """Equity after each trade. Equity <= 0 is absorbing: a wiped-out account cannot place the next trade
        (the engine stops entering after ruin too), so the path stays at 0 instead of 'recovering'."""
        x = np.atleast_2d(x)
        start = np.ones((len(x), 1))
        if compounding:
            p = capital * np.concatenate((start, np.cumprod(np.maximum(1.0 + x, 0.0), axis=1)), axis=1)
        else:
            p = capital + np.concatenate((start * 0.0, np.cumsum(x, axis=1)), axis=1)
        dead = np.maximum.accumulate(p <= 0, axis=1)
        return np.where(dead, 0.0, p)

    paths = to_paths(samples)
    finals = (paths[:, -1] / capital - 1.0) * 100.0
    dds = [_max_dd_pct(p) for p in paths]
    fan = _fan(paths)
    real_path = to_paths(real_values)[0]
    fan["real"] = np.round(real_path[fan["x"]], 2).tolist()
    try:  # early-warning rules, path archetypes, path PCA (core/analytics_ml.py)
        from backend.app.core.analytics_ml import mc_ml
        ml = mc_ml(paths, capital, real_path)
    except Exception as e:
        ml = {"error": str(e)}
    return {
        "ml": ml,
        "dd_hist": _dd_hist(dds, _max_dd_pct(real_path)),  # closed-trade equity, same basis as the simulations
        "stop_rule": _stop_rule(dds, _max_dd_pct(real_path)),
        "x_axis": "trade",
        "resampled": "return_on_equity" if compounding else ("pnl (overlapping trades)" if overlap else "pnl"),
        "total_return_pct": _pct(finals),
        "max_drawdown_pct": _pct(dds),
        "prob_loss_pct": round(float(np.mean(finals < 0) * 100.0), 2),
        "risk_of_ruin_pct": round(float(np.mean(np.asarray(dds) >= ruin_dd) * 100.0), 2),
        "fan": fan,
    }


def _synthetic_markets(df, signal_fn, engine: StrategyEngine, method: str, n_sims: int,
                       rng: np.random.Generator, real: Dict[str, Any], block_size: int,
                       ruin_dd: float, parallel: Optional[Tuple] = None) -> Dict[str, Any]:
    """parallel = (dataset, code, settings dict): spread the simulations over worker processes. The main process
    walks the random generator exactly as the sequential loop does and hands each worker the generator state
    for its simulation, so every synthetic market, and therefore every result, is identical to a sequential run."""
    closes = df["close"].to_numpy(float)
    floor = closes[0] * 1e-3
    steps = len(df)
    cols = np.unique(np.linspace(0, steps - 1, min(steps, FAN_POINTS)).astype(int))
    states, floored = [], 0
    for _ in range(n_sims):
        states.append(copy.deepcopy(rng.bit_generator.state))
        path = synthetic_closes(method, closes, rng, block_size)
        floored += int(path.min() <= floor)
        rng.integers(0, len(df), size=len(path))  # the draw synthetic_ohlcv makes, so the next state matches
    tasks = [(state, method, block_size) for state in states]
    if parallel and n_sims * steps >= PARALLEL_MIN_WORK:  # small jobs finish before a pool would start
        dataset, code, settings = parallel
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_mc_worker,
                                 initargs=(dataset, code, settings)) as pool:
            outs = list(pool.map(_mc_sim, tasks, chunksize=max(1, n_sims // (workers * 4))))
    else:  # explicit context, not the worker global: two requests in one process must not share data
        ctx = {"df": df, "fn": signal_fn, "engine": engine, "closes": closes}
        outs = [_mc_sim(t, ctx) for t in tasks]
    done = [o for o in outs if o is not None]
    if not done:
        raise ValueError("Strategy failed on every synthetic path")
    rets = [o["total_return_pct"] for o in done]
    dds = [o["max_drawdown_pct"] for o in done]
    sharpes_arr = np.asarray([o["sharpe_ratio"] for o in done])
    return {
        "x_axis": "bar",
        "total_return_pct": _pct(rets),
        "max_drawdown_pct": _pct(dds),
        "sharpe_ratio": _pct(list(sharpes_arr)),
        # Share of random markets where the strategy did at least as well as on real data.
        "p_value": round(float((np.sum(sharpes_arr >= real["sharpe_ratio"]) + 1) / (len(sharpes_arr) + 1)), 4),
        "prob_loss_pct": round(float(np.mean(np.asarray(rets) < 0) * 100.0), 2),
        "risk_of_ruin_pct": round(float(np.mean(np.asarray(dds) >= ruin_dd) * 100.0), 2),
        "failed_sims": len(outs) - len(done),
        "dd_hist": _dd_hist(dds, real["max_drawdown_pct"]),
        # Additive models (random walks, Brownian) can cross zero; those paths were floored at 0.1% of the start.
        "floored_paths": floored,
        "fan": _fan_cols(np.vstack([o["equity_cols"] for o in done]), cols),
    }


# ---------------------------------------------------------------- one synthetic simulation (worker side)
_MC: Dict[str, Any] = {}


def _init_mc_worker(dataset, code, settings) -> None:
    from backend.app.core.strategy_runner import compile_strategy
    from backend.app.data.loader import load_dataset
    df = load_dataset(*dataset)
    fn, _ = compile_strategy(code)
    _MC.update(df=df, fn=fn, engine=StrategyEngine(StrategySettings(**settings)), closes=df["close"].to_numpy(float))


def _mc_sim(task, ctx: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """ctx = the caller's data (sequential run); None in a worker process, which has its own _MC."""
    state, method, block_size = task
    ctx = _MC if ctx is None else ctx
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    df, closes = ctx["df"], ctx["closes"]
    syn = synthetic_ohlcv(df, synthetic_closes(method, closes, rng, block_size), rng)
    try:
        out = ctx["engine"].run(syn, ctx["fn"](syn.copy()))
    except Exception:
        return None
    m = out["metrics"]
    steps = len(df)
    cols = np.unique(np.linspace(0, steps - 1, min(steps, FAN_POINTS)).astype(int))
    return {"total_return_pct": m["total_return_pct"], "max_drawdown_pct": m["max_drawdown_pct"],
            "sharpe_ratio": m["sharpe_ratio"], "equity_cols": out["equity"][cols]}
