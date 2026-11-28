import threading
import json
import time
import os
from functools import lru_cache
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Annotated, Optional, Dict, Any, List, Literal

import numpy as np
import pandas as pd

from backend.app.data.instruments import all_instruments
from backend.app.data.loader import DATA_DIR, event_days, TIMEFRAMES, TIMEFRAME_PATTERN, intrabar_paths, list_data_files, load_dataset, resolve_dataset
from backend.app.core import trials
from backend.app.core.strategy_engine import StrategyEngine, StrategySettings
from backend.app.core.overlay import search as overlay_search
from backend.app.core.portfolio import combine
from backend.app.core.confidence import confidence_report, daily_returns, edge_factor
from backend.app.core.analytics import tear_sheet
from backend.app.core.verdict import verdict as make_verdict, verdict_inputs
from backend.app.core.forecast import live_forecast
from backend.app.core.metrics import daily_pnl, extremes_index, split_report, overall_fitness, submission_checks, yearly_table, breakdown
from backend.app.core.monte_carlo import METHODS, TRADE_METHODS, run_monte_carlo
from backend.app.core.optimizer import (stop_target_grid, NEWS_EVENTS, news_search, FITNESS, RobustnessCriteria, WalkForwardConfig, execution_stress, optimize,
                                        sensitivity, walk_forward, walk_forward_matrix)
from backend.app.core.stress import best_of_n, edge_evidence, execution_mc, trade_removal
from backend.app.core.prop_firm import PLANS, PropRules, days_from_equity, haircut_days, prop_firm_monte_carlo, prop_scan
from backend.app.core.robustness import multi_asset, random_entries, validate
from backend.app.core.runs import compare_runs, load_run, list_runs, delete_runs, provenance, save_run
from backend.app.core.signal_lab import cost_in_ticks, scan
from backend.app.core.strategy_runner import compile_strategy, detect_lookahead
from backend.app.core.templates import TEMPLATES, load_saved, save_strategy, delete_strategy

app = FastAPI(title="Interactive Backtest Factory API", version="1.0.0")

@app.middleware("http")
async def no_stale_frontend(request, call_next):
    """The UI is a few small local files: always revalidate them so an edited app.js is never served stale."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# This server runs whatever Python it is sent. No CORS headers, so other websites cannot call it from a browser;
# only local host names, so a page cannot reach it through DNS rebinding either.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


class StrategyProperties(BaseModel):
    """TradingView-style strategy properties (see StrategySettings)."""
    initial_capital: float = Field(default=10000.0, ge=100.0)
    order_size_type: Literal["percent_of_equity", "cash", "fixed"] = "percent_of_equity"
    order_size: float = Field(default=100.0, gt=0.0)
    pyramiding: int = Field(default=1, ge=1, le=100)
    commission_type: Literal["percent", "cash_per_order", "cash_per_contract"] = "percent"
    commission_value: float = Field(default=0.05, ge=0.0)
    slippage_type: Literal["percent", "ticks", "range", "impact"] = "percent"
    slippage_value: float = Field(default=0.02, ge=0.0)
    tick_size: float = Field(default=0.01, gt=0.0)
    process_orders_on_close: bool = False
    direction: Literal["long_only", "long_short", "short_only"] = "long_only"
    stop_loss_pct: float = Field(default=0.0, ge=0.0)
    take_profit_pct: float = Field(default=0.0, ge=0.0)
    trailing_stop_pct: float = Field(default=0.0, ge=0.0)
    stop_basis: Literal["price", "capital", "points", "atr"] = "price"
    atr_period: int = Field(default=14, ge=1, le=500)
    news_before_min: float = Field(default=0.0, ge=0.0, le=1440.0)
    news_after_min: float = Field(default=0.0, ge=0.0, le=1440.0)
    news_flatten: bool = False
    news_events: str = Field(default="", max_length=500)
    skip_event_days: str = Field(default="", max_length=500)
    risk_free_rate: float = Field(default=0.02, ge=0.0)
    point_value: float = Field(default=1.0, gt=0.0)
    min_avg_trade: Optional[float] = Field(default=None, ge=0.0)
    bar_magnifier: bool = True  # only takes effect when the timeframe is coarser than the stored bars
    whole_contracts: bool = False
    max_volume_pct: float = Field(default=0.0, ge=0.0, le=100.0)


class BacktestRequest(StrategyProperties):
    filename: str
    strategy_code: str
    timeframe: str = Field("raw", pattern=TIMEFRAME_PATTERN)
    start_date: Optional[str] = None  # YYYY-MM-DD, inclusive
    end_date: Optional[str] = None
    label: Optional[str] = Field(default=None, max_length=80)
    oos_pct: float = Field(default=0.0, ge=0.0, le=90.0)  # last share of bars reported separately as out-of-sample
    haircut: bool = False  # Monte Carlo / prop firm: simulate the edge left after the search, not the backtest's

    def dataset(self):
        return (self.filename, self.timeframe, self.start_date, self.end_date)

    def settings(self) -> StrategySettings:
        return StrategySettings(**{k: getattr(self, k) for k in StrategyProperties.model_fields})


class MonteCarloRequest(BacktestRequest):
    method: Literal[METHODS] = "trade_shuffle"
    n_sims: int = Field(default=200, ge=10, le=2000)
    seed: int = 42
    ruin_drawdown_pct: float = Field(default=50.0, gt=0.0, le=100.0)
    block_size: int = Field(default=24, ge=1, le=1000)


class ParamRange(BaseModel):
    start: float
    stop: float
    step: float = 0.0


class CriteriaModel(BaseModel):
    min_avg_oos_net_profit: Optional[float] = 0.0
    min_avg_oos_profit_factor: Optional[float] = 1.1
    min_profitable_runs_pct: Optional[float] = 60.0
    max_single_run_profit_pct: Optional[float] = 50.0
    min_trades_per_oos_run: Optional[int] = 30
    min_wfe_pct: Optional[float] = 50.0
    max_oos_drawdown_pct: Optional[float] = 40.0


class OptimizeRequest(BacktestRequest):
    ranges: Dict[str, ParamRange] = Field(default_factory=dict)
    fitness: Literal[FITNESS] = "profit_factor"
    custom_metric: str = Field(default="", max_length=500)  # fitness "custom": formula over the metrics

    def fit(self) -> str:
        return f"custom:{self.custom_metric}" if self.fitness == "custom" else self.fitness
    min_trades: int = Field(default=30, ge=0)
    holdout_pct: float = Field(default=30.0, ge=0.0, le=90.0)  # grid only: final share kept out of the ranking
    max_evals: Optional[int] = Field(default=None, ge=1)  # grid only: random sample of the grid
    events: List[str] = Field(default_factory=lambda: list(NEWS_EVENTS), max_length=12)  # news search only
    stops: List[float] = Field(default_factory=list, max_length=40)  # stop / target grid only
    targets: List[float] = Field(default_factory=list, max_length=40)
    files: List[str] = Field(default_factory=list, max_length=12)  # multi-asset only: files compared with `filename`
    plateau_frac: float = Field(default=0.7, gt=0.0, le=1.0)
    steps: Dict[str, float] = Field(default_factory=dict)  # sensitivity only: parameter -> step size
    n: int = Field(default=2, ge=1, le=5)
    fine_timeframe: str = Field("1m", pattern=TIMEFRAME_PATTERN)  # signal lab bars / overlay execution bars
    lockbox_start: Optional[str] = None  # robustness only: research ends the day before, then one look at the rest
    # Walk-forward only
    is_days: int = Field(default=365, ge=7)
    oos_days: int = Field(default=91, ge=1)
    anchored: bool = False
    criteria: CriteriaModel = Field(default_factory=CriteriaModel)
    # Walk-Forward Matrix only: number of OOS runs x OOS % of each window
    wfm_runs: List[Annotated[int, Field(ge=1, le=100)]] = Field(default_factory=lambda: [4, 6, 8, 10], min_length=3, max_length=8)
    wfm_oos: List[Annotated[float, Field(gt=0, lt=100)]] = Field(default_factory=lambda: [10.0, 15.0, 20.0, 25.0, 30.0], min_length=3, max_length=8)
    # Stress only: execution / parameter Monte Carlo and the best-of-N random benchmark
    sims: int = Field(default=200, ge=10, le=2000)
    cost_max: float = Field(default=2.0, ge=1.0, le=10.0)
    jitter: float = Field(default=0.10, ge=0.0, le=0.5)
    skip_p: float = Field(default=0.05, ge=0.0, le=0.5)
    n_random: Optional[int] = Field(default=None, ge=1, le=100000)  # None: the trials registry's effective count
    reps: int = Field(default=300, ge=50, le=5000)  # engine runs of random rivals

    def fitted_keys(self):
        """Parameters with a step in the Optimize table: the ones the search fitted, so the ones to nudge."""
        keys = {k for k, r in self.ranges.items() if r.step}
        return keys or None

    def range_dict(self):
        return {k: v.model_dump() for k, v in self.ranges.items()}


class PropFirmRequest(BacktestRequest):
    contracts: List[Annotated[float, Field(gt=0, le=1000)]] = Field(default_factory=lambda: [1.0], min_length=1, max_length=20)
    start_balance: float = Field(default=50_000.0, gt=0)
    profit_target: float = Field(default=3_000.0, gt=0)
    max_drawdown: float = Field(default=2_000.0, gt=0)
    daily_loss_limit: Optional[float] = Field(default=1_000.0, gt=0)
    max_days: int = Field(default=60, ge=1, le=1000)
    trail_stop_offset: Optional[float] = None
    n_sims: int = Field(default=1000, ge=10, le=20000)
    seed: int = 42


def _vix() -> Optional[pd.DataFrame]:
    """Daily VIX from any dataset detected as VIX, used to label market regimes (read-only)."""
    vix_file = _vix_file()
    if not vix_file:
        return None
    try:
        return _vix_bars(vix_file, os.path.getmtime(resolve_dataset(vix_file)))
    except Exception:  # file removed or unreadable since start: regimes become "unknown", the run goes on
        _vix_file.cache_clear()
        return None


@lru_cache(maxsize=1)  # ponytail: found once per server start; restart after adding a VIX file
def _vix_file() -> Optional[str]:
    return next((f["filename"] for f in list_data_files() if f["instrument"] == "VIX"), None)


@lru_cache(maxsize=1)  # own cache, so VIX never evicts the dataset being backtested
def _vix_bars(vix_file: str, mtime: float) -> pd.DataFrame:
    return load_dataset(vix_file)


def _intrabar(req: BacktestRequest, df: pd.DataFrame):
    if not req.bar_magnifier or req.timeframe == "raw":
        return None
    return intrabar_paths(req.filename, df, req.start_date, req.end_date)


def _prepare(req: BacktestRequest):
    try:
        df = load_dataset(req.filename, req.timeframe, req.start_date, req.end_date)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Data loading failed: {str(e)}")
    signal_fn, error = compile_strategy(req.strategy_code)
    if error:
        raise HTTPException(status_code=400, detail=error)
    return df, _Guarded(signal_fn)


class _Guarded:
    """The strategy function with its runtime errors raised as ValueError, which every endpoint answers with 400."""
    def __init__(self, fn):
        self._fn = fn

    def __call__(self, *a, **k):
        try:
            return self._fn(*a, **k)
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Runtime Error in strategy code: {type(e).__name__}: {e}") from e

    def __getattr__(self, name):  # .plots and friends are set on the original function while it runs
        return getattr(self._fn, name)

def _confidence(req: BacktestRequest, df: pd.DataFrame, equity: np.ndarray) -> Optional[Dict[str, Any]]:
    tried = trials.peek(req.strategy_code, req.dataset())
    return confidence_report(daily_returns(equity, df["trade_day"].to_numpy(), req.initial_capital),
                             df["trade_day"].drop_duplicates().to_numpy(), tried["effective"], tried["total"])


def _haircut(req: BacktestRequest, df: pd.DataFrame, equity: np.ndarray) -> Optional[Dict[str, Any]]:
    """The share of the edge to simulate, from the same numbers the Summary shows."""
    conf = _confidence(req, df, equity) if req.haircut else None
    if conf is None:
        return None
    return {"factor": round(edge_factor(conf), 4), "sharpe": conf["sharpe"], "haircut_sharpe": conf["haircut_sharpe"],
            "n_trials": conf["n_trials"]}


def _np_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def fast_json(content: Dict[str, Any]) -> Response:
    """Same JSON as FastAPI's default path (json.dumps, NaN refused), without the slow recursive jsonable_encoder
    pass over large payloads (candles, equity, trades)."""
    return Response(json.dumps(content, allow_nan=False, separators=(",", ":"), default=_np_default),
                    media_type="application/json")


MAX_CHART_BARS = 30000


def chart_payload(df: pd.DataFrame, equity: np.ndarray, markers: List[Dict[str, Any]],
                  plots: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Candles for the most recent MAX_CHART_BARS bars; the equity curve is thinned over the full range."""
    n = len(df)
    first = max(0, n - MAX_CHART_BARS)
    view = df.iloc[first:]
    candles = [
        {"time": int(t), "open": float(o), "high": float(h), "low": float(lo), "close": float(c), "volume": float(v)}
        for t, o, h, lo, c, v in zip(view["unix_time"], view["open"], view["high"], view["low"], view["close"], view["volume"])
    ]
    first_time = int(df["unix_time"].iloc[first])

    peaks = np.maximum.accumulate(equity)
    dd = (equity - peaks) / np.where(peaks == 0, 1.0, peaks) * 100.0
    idx = extremes_index(equity, dd)
    times = df["unix_time"].to_numpy()
    equity_curve = [{"time": int(times[i]), "equity": round(float(equity[i]), 2), "drawdown_pct": round(float(dd[i]), 2)}
                    for i in idx]
    return {
        "candles": candles,
        "markers": [m for m in markers if m["time"] >= first_time],
        "equity_curve": equity_curve,
        "chart_window": {"shown_bars": n - first, "total_bars": n},
        "plots": [{"name": name, "pane": p["pane"],
                   "points": [{"time": int(t), "value": float(v)}
                              for t, v in zip(view["unix_time"], p["values"][first:]) if np.isfinite(v)]}
                  for name, p in (plots or {}).items()],
    }


@app.get("/api/data/files")
def get_files():
    files = list_data_files()
    return {"files": files, "timeframes": list(TIMEFRAMES)}


class LabRunRequest(BaseModel):
    filename: str
    capital: float = Field(default=1_000_000, gt=0)
    target_vol: float = Field(default=0.40, gt=0, le=5)
    lookback_days: int = Field(default=252, ge=5, le=2000)


@app.post("/api/lab/tsmom")
def lab_tsmom(req: LabRunRequest):
    """MOP (2012) TSMOM on one continuous future plus Corsi (2009) HAR-RV on its last 3 years of 5-minute bars."""
    from backend.app.core import lab_models as lm
    from backend.app.core.metrics import probabilistic_sharpe
    from backend.app.data.instruments import get_instrument
    files = {f["filename"]: f for f in list_data_files()}
    if req.filename not in files:
        raise HTTPException(404, "dataset not found")
    inst = get_instrument(files[req.filename].get("instrument"))
    if not inst:
        raise HTTPException(400, "unknown instrument: point value needed")
    daily = load_dataset(req.filename, "1D").set_index("dt")
    out = lm.tsmom_futures(daily["close"], inst["point_value"], req.capital, req.lookback_days, req.target_vol)
    pnl = out["pnl"].dropna()
    if len(pnl) < 30:
        raise HTTPException(400, "not enough daily history for the lookback")
    x = pnl.to_numpy() / req.capital
    sr_d = float(x.mean() / x.std()) if x.std() > 0 else 0.0
    eq = pnl.cumsum()
    dd = float((eq - eq.cummax()).min())
    end = daily.index[-1]
    intraday = load_dataset(req.filename, "5m", start=str((end - pd.Timedelta(days=3 * 365)).date()))
    har = lm.har_fit(lm.realized_vol(intraday.set_index("dt")["close"],
                                      day=intraday["trade_day"].to_numpy()))
    # Realized GARCH (HHS 2012): r = session open-to-close log return (demeaned), x = 5-minute realized variance.
    rv = lm.realized_vol(intraday.set_index("dt")["close"], day=intraday["trade_day"].to_numpy())
    g = intraday.groupby("trade_day")
    oc = np.log(g["close"].last() / g["open"].first())
    oc.index = rv.index
    try:
        rg = lm.fit_realized_garch((oc - oc.mean()).to_numpy(), (rv ** 2).to_numpy())
    except Exception as e:  # report, don't fail the run
        rg = {"error": str(e)}
    return {
        "instrument": inst["symbol"], "point_value": inst["point_value"],
        "start": str(pnl.index[0].date()), "end": str(pnl.index[-1].date()), "days": int(len(pnl)),
        "sharpe_annual": sr_d * np.sqrt(261), "psr_vs_0": probabilistic_sharpe(x, 0.0),
        "ann_return_pct": float(x.mean() * 261 * 100), "ann_vol_pct": float(x.std() * np.sqrt(261) * 100),
        "max_dd": dd, "net_pnl": float(pnl.sum()),
        "current": {"signal": float(out["signal"].iloc[-1]), "contracts": float(out["contracts"].iloc[-1])},
        "equity": [{"time": int(t.timestamp()), "value": float(v)} for t, v in eq.iloc[::max(1, len(eq) // 600)].items()],
        "har": har, "realized_garch": rg,
        "notes": "Gross of costs and slippage. Single instrument: MOP's Sharpe > 1 is for 58 diversified futures.",
    }


class LabFrontierRequest(BaseModel):
    filenames: List[str]
    rf: float = Field(default=0.0, ge=-0.5, le=0.5)
    years: float = Field(default=5.0, gt=0, le=100)


@app.post("/api/lab/frontier")
def lab_frontier(req: LabFrontierRequest):
    """Markowitz/Merton frontier over continuous futures. Daily returns = dollar P&L of one contract / the contract's
    notional today (last price x point value): additive back-adjustment keeps price differences exact, while a %
    return on adjusted prices would not be. Annualised with 261 days; rf is an annual excess-return hurdle."""
    from backend.app.core import frontier as fr
    from backend.app.data.instruments import get_instrument
    files = {f["filename"]: f for f in list_data_files()}
    cols = {}
    for fn in req.filenames:
        if fn not in files:
            raise HTTPException(404, f"dataset not found: {fn}")
        inst = get_instrument(files[fn].get("instrument"))
        if not inst:
            raise HTTPException(400, f"unknown instrument for {fn}")
        d = load_dataset(fn, "1D").set_index("dt")["close"]
        d = d[d.index >= d.index[-1] - pd.Timedelta(days=int(365.25 * req.years))]
        if inst["symbol"] in cols:
            raise HTTPException(400, f"{inst['symbol']} picked twice")
        cols[inst["symbol"]] = d.diff() / d.iloc[-1]
    if len(cols) < 2:
        raise HTTPException(400, "pick at least two instruments")
    df = pd.DataFrame(cols).dropna()
    if len(df) < 120:
        raise HTTPException(400, "fewer than 120 common days")
    mu = df.mean().to_numpy() * 261
    cov = df.cov().to_numpy() * 261
    out = fr.analyse(mu, cov, req.rf, list(df.columns))
    out.update({"start": str(df.index[0].date()), "end": str(df.index[-1].date()), "days": int(len(df)),
                "corr": df.corr().round(3).values.tolist()})
    return out


_HYBRID_CACHE: Dict[str, Any] = {}


@app.get("/api/lab/hybrid")
def lab_hybrid(symbols: str = "ES,NQ,GC", target_vol: float = 0.10, capital: float = 1_000_000):
    """8 hybrids (signal x vol model x combiner), monthly, after costs; DSR of the best, PBO over all 8,
    and the QLIKE / Diebold-Mariano contest between the two volatility forecasts."""
    from backend.app.core import hybrid as hy
    key = f"{symbols}|{target_vol}|{capital}"
    if key not in _HYBRID_CACHE:
        syms = [x.strip().upper() for x in symbols.split(",") if x.strip()]
        if len(syms) < 2:
            raise HTTPException(400, "need at least two instruments")
        try:
            assets = hy.load_assets(syms)
        except KeyError as e:
            raise HTTPException(404, f"no continuous 1m data for {e}")
        g = hy.run_grid(assets, capital, target_vol)
        out = hy.summarize(g, capital, target_vol)
        out["vol_contest"] = hy.vol_contest(g["vols"], g["dp"])
        out["symbols"] = syms
        _HYBRID_CACHE[key] = out
    return _HYBRID_CACHE[key]


@app.get("/api/lab/hypotheses")
def lab_hypotheses():
    """Results of the pre-registered tests (docs/preregistration-2026-11-19.md), built by
    python -m backend.app.core.run_hypotheses."""
    path = os.path.join(os.path.dirname(__file__), "../../data/derived/hypotheses.json")
    if not os.path.exists(path):
        raise HTTPException(404, "run python -m backend.app.core.run_hypotheses first")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@app.get("/api/workshop/blocks")
def workshop_blocks():
    from backend.app.core import workshop as ws
    return {"blocks": {k: {"label": v["label"], "level": v["level"],
                           "params": {p: {"default": d, "min": lo, "max": hi} for p, (d, lo, hi) in v["params"].items()}}
                       for k, v in ws.BLOCKS.items()}}


@app.get("/api/workshop/ledger")
def workshop_ledger(name: str):
    from backend.app.core import workshop as ws
    return ws.ledger_load(name)


class WorkshopRun(BaseModel):
    name: str
    symbols: List[str]
    timeframe: str = "1D"
    is_end: str = "2020-12-31"
    signals: List[Dict[str, Any]]
    combine: str = "mean"
    filter: str = "none"
    sizing: Dict[str, Any] = {"method": "vol_target", "target": 0.10}
    rebalance: str = "monthly"
    costs: Dict[str, float] = {"commission": 2.5, "slippage_ticks": 1.0}
    capital: float = 1_000_000
    hypothesis: Dict[str, str] = {}
    grid: Optional[Dict[str, Any]] = None
    show_oos: bool = False


@app.post("/api/workshop/run")
def workshop_run(req: WorkshopRun):
    """Runs the strategy through the institutional gates. Bars are Level-1 candles from the continuous files."""
    from backend.app.core import workshop as ws
    from backend.app.data.instruments import get_instrument
    if req.timeframe not in ("1D", "4h", "1h", "30m", "15m"):
        raise HTTPException(400, "timeframe must be 1D, 4h, 1h, 30m or 15m")
    if req.rebalance not in ("monthly", "weekly", "bar"):
        raise HTTPException(400, "rebalance must be monthly, weekly or bar")
    files = {f["instrument"]: f["filename"] for f in reversed(list_data_files())
             if f["filename"].startswith("market/futures_1m/") and f["filename"].endswith(".csv")}
    frames, insts = {}, {}
    for sym in req.symbols:
        if sym not in files:
            raise HTTPException(404, f"no continuous bar data for {sym}")
        inst = get_instrument(sym)
        frames[sym] = load_dataset(files[sym], req.timeframe).set_index("dt")
        insts[sym] = {"point_value": inst["point_value"], "tick": inst["tick_size"]}
    try:
        return ws.evaluate(req.dict(), frames, insts)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/lab/levels")
def lab_levels():
    """H5/H6: information kept at each data level (L2, L1, candles), from the same MBO messages."""
    path = os.path.join(os.path.dirname(__file__), "../../data/derived/levels.json")
    if not os.path.exists(path):
        raise HTTPException(404, "order books are still being rebuilt from MBO; run python -m backend.app.core.run_levels after")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------- Paper lab: paper -> analysis -> verified code -> measured -> Test ----------
from fastapi import Request


@app.get("/api/paper/status")
def paper_status():
    from backend.app.core import paper_lab as pl
    return pl.claude_status()


@app.get("/api/paper/list")
def paper_list():
    from backend.app.core import paper_lab as pl
    return {"papers": pl.list_papers()}


@app.post("/api/paper/upload")
async def paper_upload(request: Request, filename: str = "paper.pdf"):
    """Body = the raw PDF bytes (Content-Type: application/pdf)."""
    from backend.app.core import paper_lab as pl
    data = await request.body()
    if not data.startswith(b"%PDF") or len(data) > 60 * 1024 * 1024:
        raise HTTPException(400, "send a PDF under 60 MB")
    try:
        return pl.ingest(data, os.path.basename(filename)[:200])
    except Exception as e:
        raise HTTPException(400, f"could not read the PDF: {e}")


@app.get("/api/paper/{pid}")
def paper_get(pid: str):
    from backend.app.core import paper_lab as pl
    try:
        d = pl.get(pid)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not d["meta"]:
        raise HTTPException(404, "paper not found")
    return d


@app.post("/api/paper/{pid}/analyze")
def paper_analyze(pid: str, model: str = "opus"):
    from backend.app.core import paper_lab as pl
    if model not in ("opus", "sonnet"):
        raise HTTPException(400, "model must be opus or sonnet")
    st = pl.claude_status()
    if not st["ok"]:
        raise HTTPException(503, f"claude CLI is not ready: {st['reason']}. Run `claude` in a terminal and log in (/login).")
    pl.analyze_async(pid, model)
    return {"status": "reading"}


@app.put("/api/paper/{pid}/analysis")
def paper_set_analysis(pid: str, analysis: Dict[str, Any]):
    from backend.app.core import paper_lab as pl
    try:
        pl.set_analysis(pid, analysis)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return pl.get(pid)


class PaperCode(BaseModel):
    code: str


@app.put("/api/paper/{pid}/code")
def paper_set_code(pid: str, req: PaperCode):
    from backend.app.core import paper_lab as pl
    return pl.set_code(pid, req.code)


class PaperMeasure(BaseModel):
    symbols: List[str]
    timeframe: str = "1D"
    is_end: str = "2020-12-31"
    sizing: Dict[str, Any] = {"method": "vol_target", "target": 0.10}
    rebalance: str = "bar"
    costs: Dict[str, float] = {"commission": 2.5, "slippage_ticks": 1.0}
    capital: float = 1_000_000
    show_oos: bool = False
    grid: Optional[Dict[str, Any]] = None


@app.post("/api/paper/{pid}/measure")
def paper_measure(pid: str, req: PaperMeasure):
    from backend.app.core import paper_lab as pl
    from backend.app.data.instruments import get_instrument
    if req.timeframe not in ("1D", "4h", "1h", "30m", "15m"):
        raise HTTPException(400, "timeframe must be 1D, 4h, 1h, 30m or 15m")
    files = {f["instrument"]: f["filename"] for f in reversed(list_data_files())
             if f["filename"].startswith("market/futures_1m/") and f["filename"].endswith(".csv")}
    frames, insts = {}, {}
    for sym in req.symbols:
        if sym not in files:
            raise HTTPException(404, f"no continuous bar data for {sym}")
        inst = get_instrument(sym)
        frames[sym] = load_dataset(files[sym], req.timeframe).set_index("dt")[["open", "high", "low", "close", "volume"]]
        insts[sym] = {"point_value": inst["point_value"], "tick": inst["tick_size"]}
    try:
        return pl.measure(pid, frames, insts, req.dict())
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))


def _lab_frames(symbols, timeframe):
    from backend.app.data.instruments import get_instrument
    if timeframe not in ("1D", "4h", "1h", "30m", "15m"):
        raise HTTPException(400, "timeframe must be 1D, 4h, 1h, 30m or 15m")
    if not symbols or len(set(symbols)) != len(symbols):
        raise HTTPException(400, "choose distinct instruments")
    files = {f["instrument"]: f["filename"] for f in reversed(list_data_files())
             if f["filename"].startswith("market/futures_1m/") and f["filename"].endswith(".csv")}
    frames, insts = {}, {}
    for sym in symbols:
        if sym not in files:
            raise HTTPException(404, f"no continuous bar data for {sym}")
        inst = get_instrument(sym)
        frames[sym] = load_dataset(files[sym], timeframe).set_index("dt")[["open", "high", "low", "close", "volume"]]
        insts[sym] = {"point_value": inst["point_value"], "tick": inst["tick_size"]}
    return frames, insts


@app.post("/api/paper/{pid}/local")
def paper_local_read(pid: str):
    """Read a paper with local rules only (no AI call, no tokens)."""
    from backend.app.core import paper_lab as pl, paper_local
    try:
        meta = pl._read(pid, "meta.json")
    except ValueError:
        meta = None
    if not meta:
        raise HTTPException(404, "no such paper")
    text = pl._read(pid, "text.txt") or ""
    out = paper_local.read(text)
    pl._write(pid, "local.json", out)
    return out


@app.post("/api/paper/{pid}/layout")
def paper_layout_read(pid: str):
    """Formulas and tables from character positions: cropped images (exact) + position-based text rebuild."""
    from backend.app.core import paper_lab as pl, paper_layout
    try:
        meta = pl._read(pid, "meta.json")
    except ValueError:
        meta = None
    if not meta:
        raise HTTPException(404, "no such paper")
    cached = pl._read(pid, "layout.json")
    if cached is not None:
        return cached
    d = pl._dir(pid)
    out = paper_layout.analyze(os.path.join(d, "paper.pdf"), os.path.join(d, "layout"))
    pl._write(pid, "layout.json", out)
    return out


@app.get("/api/paper/{pid}/asset/{name}")
def paper_asset(pid: str, name: str):
    from fastapi.responses import FileResponse
    from backend.app.core import paper_lab as pl
    if not re.fullmatch(r"[ft]\d{1,3}_\d{1,4}\.png", name):
        raise HTTPException(404, "not found")
    try:
        path = os.path.join(pl._dir(pid), "layout", name)
    except ValueError:
        raise HTTPException(404, "not found")
    if not os.path.isfile(path):
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="image/png")


class DiscoveryRun(BaseModel):
    symbols: List[str] = ["ES", "NQ", "GC"]
    timeframe: str = "1D"
    is_end: str = "2020-12-31"
    paper_id: Optional[str] = None
    filters: List[str] = ["none", "vol_low", "vol_high", "trend_align"]
    pairs: bool = True
    target: float = 0.10
    capital: float = 1_000_000
    costs: Dict[str, float] = {"commission": 2.5, "slippage_ticks": 1.0}
    show_oos: bool = False
    vol_est: Literal["ewma", "gk"] = "ewma"


class IntradayRun(BaseModel):
    dataset: str = "market/futures_1m_unadj/NQ_1m_FrontMonth_Unadj_2014-2026_NY.csv"
    timeframe: Literal["5m", "15m"] = "5m"
    start: str = "2023-01-01"
    is_end: str = "2025-12-31"  # after this: lockbox, opened only on request and counted
    symbol: Literal["MNQ", "MES", "NQ", "ES"] = "MNQ"
    risk_usd: float = Field(300.0, gt=0, le=10_000)
    funded_risk_usd: float = Field(150.0, gt=0, le=10_000)
    eval_plan: str = "topstep_50k"
    blocks: List[str] = Field(default_factory=list)  # empty = all
    gates: List[Literal["none", "rth", "high_vol", "low_vol"]] = Field(default_factory=lambda: ["none", "rth", "high_vol"])
    shortlist: int = Field(15, ge=1, le=30)
    min_trades: int = Field(100, ge=10)
    hypothesis: str = ""  # step 1: why the edge exists and what would falsify it (required to run the funnel)
    oos_end: Optional[str] = None  # sealed period = is_end .. oos_end (None = end of data)


INTRADAY_JOBS: Dict[str, Dict[str, Any]] = {}


def _intraday_job(job_id: str, req: IntradayRun) -> None:
    from backend.app.core import intraday_lab as L
    from backend.app.core.prop_firm import PLANS
    from backend.app.data.loader import intrabar_paths
    job = INTRADAY_JOBS[job_id]
    try:
        if req.eval_plan not in PLANS:
            raise ValueError(f"unknown plan {req.eval_plan}")
        df = load_dataset(req.dataset, req.timeframe, req.start, req.is_end)
        cands = L.space(blocks=req.blocks or None, gates=tuple(req.gates))
        job.update(stage="1/2 · 5m", total=len(cands))
        s1 = L.stage1(df, cands, req.symbol, req.risk_usd, req.min_trades,
                      progress=lambda k, n: job.update(done=k))
        ids = L.shortlist(s1, k=req.shortlist)
        job.update(stage="2/2 · 1m magnifier + prop", done=0, total=len(ids))
        s2 = L.stage2(df, intrabar_paths(req.dataset, df, req.start, req.is_end), {c["id"]: c for c in cands}, ids,
                      req.symbol, req.risk_usd, req.eval_plan, req.funded_risk_usd, n_sims=500) if ids else []
        for r in s2:
            r["gates_eval"], r["gates_funded"] = L.gates(r, "eval"), L.gates(r, "funded")
            r["export"] = L.export(next(c for c in cands if c["id"] == r["id"]), req.symbol, req.risk_usd)
        rows = [{k: r[k] for k in ("id", "label", "block", "family", "gate", "net", "trades", "sharpe", "sharpe_2x",
                                   "robust_sharpe", "ambiguous_low", "rejected", "beats_noise")} for r in s1["rows"]]
        job.update(status="done", result={"candidates": len(cands), "survivors": s1["survivors"],
                                          "families": s1["families"], "n_eff": s1["n_eff"],
                                          "noise_sharpe": s1["noise_sharpe"], "rows": rows, "stage2": s2,
                                          "is": [req.start, req.is_end]})
    except Exception as e:
        job.update(status="error", error=f"{type(e).__name__}: {e}")


@app.post("/api/intraday/run")
def intraday_run(req: IntradayRun):
    """Two-stage intraday discovery on the Test engine (docs/dev-redesign-plan.md). Runs in the background."""
    from backend.app.core import intraday_blocks as IB
    bad = [b for b in req.blocks if b not in IB.BLOCKS]
    if bad:
        raise HTTPException(400, f"unknown blocks {bad}")
    if len(req.hypothesis.strip()) < 20:
        raise HTTPException(400, "Bước 1: ghi giả thuyết (vì sao lợi thế tồn tại, điều gì sẽ bác bỏ nó) trước khi chạy")
    _intraday_log("hypotheses", {"hypothesis": req.hypothesis.strip(), "blocks": req.blocks, "is": [req.start, req.is_end]})
    job_id = uuid.uuid4().hex[:12]
    INTRADAY_JOBS[job_id] = {"status": "running", "stage": "loading", "done": 0, "total": 0, "started": time.time()}
    JOB_POOL.submit(_intraday_job, job_id, req)
    return {"job_id": job_id}


INTRADAY_DIR = os.path.join(DATA_DIR, "workshop")


def _intraday_log(name: str, rec: Dict[str, Any]) -> None:
    os.makedirs(INTRADAY_DIR, exist_ok=True)
    with open(os.path.join(INTRADAY_DIR, f"intraday_{name}.jsonl"), "a") as f:
        f.write(json.dumps({"at": time.time(), **rec}, default=str) + "\n")


def _cost(req) -> Dict[str, float]:
    from backend.app.core.intraday_lab import MICROS
    pv, fee = MICROS[req.symbol]
    return {"pts": 2 * fee / pv + 2 * 0.25, "usd": 2 * fee + 2 * 0.25 * pv}  # round trip: fees + 1 tick each side


@app.post("/api/intraday/edge")
def intraday_edge(req: IntradayRun):
    """Step 3: raw edge per hour / weekday / volatility tercile, in-sample only."""
    from backend.app.core.prop_pipeline import edge_scan
    return edge_scan(load_dataset(req.dataset, req.timeframe, req.start, req.is_end), _cost(req)["pts"])


@app.post("/api/intraday/oos")
def intraday_oos(req: IntradayRun, candidate_id: int):
    """Step 6: open the sealed period for one candidate. The first result is frozen; later calls return it and count."""
    from backend.app.core import intraday_lab as L
    from backend.app.core.prop_pipeline import oos_check, trade_stats
    cands = {c["id"]: c for c in L.space(blocks=req.blocks or None, gates=tuple(req.gates))}
    if candidate_id not in cands:
        raise HTTPException(404, "no such candidate")
    c = cands[candidate_id]
    key = f"{req.dataset}|{req.timeframe}|{req.start}|{req.is_end}|{req.symbol}|{req.risk_usd}|{L.label(c)}"
    path = os.path.join(INTRADAY_DIR, "intraday_oos.json")
    led = json.load(open(path)) if os.path.exists(path) else {}
    if key in led:
        led[key]["peeks"] += 1
    else:
        is_df = load_dataset(req.dataset, req.timeframe, req.start, req.is_end)
        after = (pd.Timestamp(req.is_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # ranges are inclusive
        oos_df = load_dataset(req.dataset, req.timeframe, after, req.oos_end)
        a = trade_stats(L.run_one(is_df, c, req.symbol, req.risk_usd)["res"]["trades"])
        b = trade_stats(L.run_one(oos_df, c, req.symbol, req.risk_usd)["res"]["trades"])
        led[key] = {"label": L.label(c), "is": a, "oos": b, **oos_check(a, b, _cost(req)["usd"]),
                    "opened_at": time.time(), "peeks": 1}
    os.makedirs(INTRADAY_DIR, exist_ok=True)
    json.dump(led, open(path, "w"), default=str)
    return led[key]


class PortfolioReq(IntradayRun):
    candidate_ids: List[int] = Field(min_length=1, max_length=8)
    risks: List[float] = Field(default_factory=lambda: [100, 150, 200, 300, 400, 600])


@app.post("/api/intraday/portfolio")
def intraday_portfolio(req: PortfolioReq):
    """Step 7: correlation of the chosen strategies (in-sample daily P&L) and the prop risk-per-trade sweep."""
    from backend.app.core import intraday_lab as L
    from backend.app.core.prop_pipeline import portfolio_risk
    cands = {c["id"]: c for c in L.space(blocks=req.blocks or None, gates=tuple(req.gates))}
    if any(i not in cands for i in req.candidate_ids):
        raise HTTPException(404, "no such candidate")
    df = load_dataset(req.dataset, req.timeframe, req.start, req.is_end)
    daily = {L.label(cands[i]): L.run_one(df, cands[i], req.symbol, req.risk_usd)["daily"] for i in req.candidate_ids}
    return portfolio_risk(daily, req.risk_usd, req.risks, req.eval_plan)


@app.get("/api/intraday/job/{job_id}")
def intraday_job(job_id: str):
    if job_id not in INTRADAY_JOBS:
        raise HTTPException(404, "no such job")
    return INTRADAY_JOBS[job_id]


@app.post("/api/intraday/meta")
def intraday_meta(req: IntradayRun, candidate_id: int):
    """Triple-barrier meta-label check of one candidate's in-sample trades (purged walk-forward, permutation p)."""
    from backend.app.core import intraday_lab as L
    from backend.app.core.meta_label import meta_label
    cands = {c["id"]: c for c in L.space(blocks=req.blocks or None, gates=tuple(req.gates))}
    if candidate_id not in cands:
        raise HTTPException(404, "no such candidate")
    df = load_dataset(req.dataset, req.timeframe, req.start, req.is_end)
    tr = [t for t in L.run_one(df, cands[candidate_id], req.symbol, req.risk_usd)["res"]["trades"] if not t["open"]]
    return meta_label(df, tr)


@app.post("/api/discovery/run")
def discovery_run(req: DiscoveryRun):
    """Every combination of ideas -> ranked, deflated, diversified short list (frozen on first run)."""
    from backend.app.core import discovery as dc, paper_lab as pl, workshop as ws
    if any(f not in ws.FILTERS for f in req.filters) or not req.filters:
        raise HTTPException(400, "unknown filter")
    seeds, paper = [], None
    if req.paper_id:
        try:
            loc = pl._read(req.paper_id, "local.json")
        except ValueError:
            raise HTTPException(404, "no such paper")
        if loc is None:
            raise HTTPException(400, "read the paper locally first")
        seeds, paper = loc.get("seeds", []), {"id": req.paper_id, "title": loc.get("title"),
                                              "families": [f["family"] for f in loc.get("families", [])]}
    frames, insts = _lab_frames(req.symbols, req.timeframe)
    cands = dc.space(seeds=seeds, filters=tuple(req.filters), pairs=req.pairs)
    led = dc.register(cands, req.symbols, req.timeframe, req.is_end + ("" if req.vol_est == "ewma" else "|gk"))
    res = dc.run(frames, insts, cands, req.is_end, req.capital, req.costs, req.target, vol_est=req.vol_est)
    if led.get("short") is None:
        led["short"], led["frozen_at"] = res["short"], time.time()
        dc.save(led)
    oos = None
    if req.show_oos:
        oos = dc.oos_for_short(res, led, req.capital)
        dc.save(led)
    res.pop("_oos")
    keep = set(led["short"]) | set(res["short"])
    src = {str(c["id"]): c["src"] for c in cands if c["id"] in keep}
    sym0 = req.symbols[0]
    export = {str(c["id"]): ws.export_for_test(c["src"], {"method": "vol_target", "target": req.target, "vol_est": req.vol_est}, c["rebalance"],
                                               req.capital, insts[sym0]["point_value"], len(req.symbols))
              for c in cands if c["id"] in keep}
    return {**res, "ledger": led, "oos": oos, "src": src, "export": export, "export_symbol": sym0, "paper": paper, "seeds": seeds,
            "symbols": req.symbols, "timeframe": req.timeframe}


class MLRun(BaseModel):
    symbols: List[str] = ["ES", "NQ", "GC"]
    is_end: str = "2020-12-31"
    target: float = 0.10


_ML_CACHE: Dict[str, Any] = {}


@app.post("/api/ml/run")
def ml_run(req: MLRun):
    """Eight classic ML models, weekly, purged expanding walk-forward inside the in-sample period."""
    from backend.app.core import ml_lab
    key = json.dumps(req.dict(), sort_keys=True)
    try:
        pd.Timestamp(req.is_end)
    except Exception:
        raise HTTPException(400, f"is_end must be a date (YYYY-MM-DD), got {req.is_end!r}")
    if key not in _ML_CACHE:
        frames, insts = _lab_frames(req.symbols, "1D")
        try:
            _ML_CACHE[key] = ml_lab.run(frames, insts, req.is_end, target=req.target)
        except (ValueError, IndexError) as e:
            raise HTTPException(400, f"not enough data for the walk-forward: {e}")
    return _ML_CACHE[key]


@app.get("/api/instruments")
def get_instruments():
    return {"instruments": all_instruments()}



@app.get("/api/strategy/templates")
def get_templates():
    builtin = [{**t, "code": t["code"].strip()} for t in TEMPLATES]
    return {"templates": list(load_saved().values()) + builtin}


class SaveStrategyRequest(BaseModel):
    name: str
    code: str


@app.post("/api/strategy/saved")
def post_saved(req: SaveStrategyRequest):
    try:
        return save_strategy(req.name, req.code)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/strategy/saved/{sid}")
def remove_saved(sid: str):
    try:
        delete_strategy(sid)
    except KeyError:
        raise HTTPException(404, "Not found")
    return {"ok": True}


class CodeRequest(BaseModel):
    strategy_code: str


@app.post("/api/strategy/params")
def get_strategy_params(req: CodeRequest):
    signal_fn, error = compile_strategy(req.strategy_code)
    if error:
        raise HTTPException(status_code=400, detail=error)
    # JSON cannot tell 1.0 from 1, so send the declared type of each default too
    types = {k: "int" if isinstance(v, int) else "float" for k, v in signal_fn.parameters.items()}
    return {"parameters": signal_fn.parameters, "types": types}


def _entry_atr(df, trades, n: int = 14):
    """ATR(n) (simple mean of true range) as known at the close of the bar BEFORE each entry bar."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
    atr = pd.Series(tr).rolling(n, min_periods=n).mean().shift(1).to_numpy()
    idx = np.searchsorted(df["unix_time"].to_numpy(), [t["entry_unix"] for t in trades])
    return [float(atr[min(i, len(atr) - 1)]) if np.isfinite(atr[min(i, len(atr) - 1)]) else None for i in idx]


def _impact_inputs(df, trades):
    """Per trade: PRIOR trade day's (High-Low)/Open and qty / that day's volume (known before the entry)."""
    g = df.groupby("trade_day").agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), v=("volume", "sum"))
    days = g.index.to_numpy()
    sig = ((g.h - g.l) / g.o).to_numpy()
    vol = g.v.to_numpy()
    td = df["trade_day"].to_numpy()
    pos = np.searchsorted(df["unix_time"].to_numpy(), [t["entry_unix"] for t in trades])
    s_out, p_out = [], []
    for t, i in zip(trades, pos):
        k = np.searchsorted(days, td[min(i, len(td) - 1)]) - 1  # prior day
        ok = k >= 0 and vol[k] > 0 and np.isfinite(sig[k])
        s_out.append(float(sig[k]) if ok else None)
        p_out.append(float(abs(t["qty"]) / vol[k]) if ok else None)
    return s_out, p_out


@app.post("/api/backtest/run")
def run_backtest(req: BacktestRequest):
    start_time = time.time()
    df, signal_fn = _prepare(req)
    try:
        signals = signal_fn(df.copy())
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Runtime Error in strategy code: {str(e)}")
    plots = {k: v for k, v in signal_fn.plots.items() if len(v["values"]) == len(df)}  # before reruns overwrite them

    try:
        intrabar = _intrabar(req, df)
        results = StrategyEngine(req.settings()).run(df, signals, intrabar)
    except ValueError as e:  # the rules cannot apply to this data or these signals: say why
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Engine execution error: {str(e)}")
    equity = results.pop("equity")
    results.pop("equity_low")  # already summarised as max_drawdown_intrabar
    results.pop("equity_high")
    results.update(chart_payload(df, equity, results.pop("markers"), plots))
    # End-of-trade-day equity at full precision, for the Portfolio tab
    last_of_day = np.flatnonzero(np.append(np.diff(df["trade_day"].to_numpy()) != 0, True))
    results["daily_equity"] = {"days": df["trade_day"].to_numpy()[last_of_day].tolist(),
                               "equity": np.round(equity[last_of_day], 2).tolist()}
    closed_trades = [t for t in results["trades"] if not t.get("open")]  # an open position is not a trade yet
    try:  # tear-sheet charts (Analytics tab); never let them break a run
        results["analytics"] = tear_sheet(results["daily_equity"]["days"], equity[last_of_day],
                                          df["close"].to_numpy()[last_of_day], closed_trades,
                                          req.initial_capital, req.point_value, _entry_atr(df, closed_trades),
                                          _impact_inputs(df, closed_trades),
                                          bench_start=float(df["close"].iloc[0]) if df["close"].iloc[0] > 0 else None)
    except Exception as e:
        results["analytics"] = {"error": f"Analytics failed: {e}"}
    if isinstance(results.get("analytics"), dict) and "error" not in results["analytics"]:
        try:  # machine-learning view of the daily returns (core/analytics_ml.py); never breaks a run
            from backend.app.core.analytics_ml import analytics_ml
            results["analytics"]["ml"] = analytics_ml(results["daily_equity"]["days"], equity[last_of_day],
                                                      df["close"].to_numpy()[last_of_day])
        except Exception as e:
            results["analytics"]["ml"] = {"error": str(e)}
    results["confidence"] = _confidence(req, df, equity)
    try:
        released = event_days("*")
    except FileNotFoundError:
        released = frozenset()
    results["breakdown"] = breakdown(results["trades"], req.initial_capital, _vix(), df, released)
    quality = df.attrs.get("quality", {})
    results["data_quality"] = quality
    results["warnings"] = list(quality.get("warnings", []))
    sig_arr = np.nan_to_num(np.asarray(signals, dtype=float))
    blocked = int((sig_arr < 0).sum()) if req.direction == "long_only" else int((sig_arr > 0).sum()) if req.direction == "short_only" else 0
    if blocked:  # the engine clips these to flat by design; say so instead of dropping them silently
        side = "short" if req.direction == "long_only" else "long"
        results["warnings"].append(f"Direction is {req.direction}: {blocked} bar(s) with a {side} signal were treated as flat. "
                                   f"Set Properties > Direction to long & short to trade them.")
    props_exits = req.stop_loss_pct or req.take_profit_pct or req.trailing_stop_pct
    if getattr(signals, "fills", None) is not None:
        results["warnings"].append("Execution comes from fill() in the code: the engine fills exactly those orders. "
                                   "Properties stop loss / take profit / trailing and bar-close timing are not used."
                                   if props_exits else "Execution comes from fill() in the code: the engine fills "
                                   "exactly those orders at those bars and prices.")
        bad = results["metrics"].get("fill_order_violations", 0)
        if bad:
            results["warnings"].insert(0, f"fill() order: on {bad} bar(s) the coded fills cannot happen in that order "
                                          "along the 1-minute price path, so those trades are not achievable as written.")
        elif intrabar is None:
            results["warnings"].append("fill() prices are checked against each bar's high/low only. Use a resampled "
                                       "timeframe with Bar magnifier on to also check the order of fills inside a bar.")
    elif getattr(signals, "exits", None) and (req.stop_loss_pct or req.take_profit_pct):
        results["warnings"].append("Stop loss / take profit come from exits() in the code; the Properties values are ignored.")
    if results["metrics"]["ruined_at"]:
        results["warnings"].insert(0, f"Account wiped out on {results['metrics']['ruined_at']} (equity <= 0): "
                                      "capital is too small for this size. No entries were possible afterwards.")
    if results["metrics"]["capacity_clipped_entries"] or results["metrics"]["exits_over_capacity"]:
        results["warnings"].append(f"Volume cap: {results['metrics']['capacity_clipped_entries']} entries reduced or refused; "
                        f"{results['metrics']['exits_over_capacity']} exits were larger than the cap and filled anyway.")
    if results["metrics"]["fills_without_impact_history"]:
        results["warnings"].append(f"Impact slippage: {results['metrics']['fills_without_impact_history']} fills had under "
                        f"5 sessions of history and paid no slippage.")
    if results["metrics"]["skipped_entries"]:
        n_skip = results["metrics"]["skipped_entries"]
        if req.order_size_type == "fixed" and req.order_size < 1:
            fix = (f"Order size {req.order_size:g} rounds down to 0 contracts with 'Whole contracts only' on. "
                   "Set order size to 1 or more, or turn 'Whole contracts only' off for fractional sizing.")
        else:
            fix = "Use fixed contracts or more capital."
        results["warnings"].insert(0, f"Entries skipped: {n_skip} entries skipped, order size gave less than one "
                                      f"whole contract. {fix}")
    if req.skip_event_days.strip():
        results["warnings"].append(f"Event days excluded: no trading on {req.skip_event_days} days "
                                   "(open positions are closed at the first bar of the day).")
    if req.news_before_min or req.news_after_min:
        results["warnings"].append(
            f"News filter: no entries from {req.news_before_min:g} min before to {req.news_after_min:g} min after "
            f"{req.news_events or 'every high-impact'} release{' (positions closed)' if req.news_flatten else ''}; "
            f"{results['metrics']['news_blocked_entries']} entry attempts blocked.")
    fc = results["metrics"].get("fill_coverage") or {}
    if fc.get("ohlc_ambiguous"):
        results["warnings"].append(
            f"Fill order guessed: {fc['ohlc_ambiguous']} of {fc['protective_exits']} stop/target exits hit a bar that "
            f"touched both levels, so the OHLC path decided which filled. Closed-trade net would be "
            f"{fc['ambiguous_pnl_low']} … {fc['ambiguous_pnl_high']} the other way round. The bar magnifier resolves this.")
    log = results["metrics"].get("entry_log") or []
    if log:
        by = {}
        for e in log:
            k = e["reason"].split(":")[0]
            by[k] = by.get(k, 0) + 1
        results["warnings"].append("Refused entries: " + ", ".join(f"{v} × {k}" for k, v in by.items())
                                   + f" (Trades tab lists each one{'; first 1000 kept' if results['metrics']['entry_log_total'] > len(log) else ''}).")
    lookahead = detect_lookahead(signal_fn, df, signals)
    if lookahead:
        results["warnings"].insert(0, lookahead)

    m = results["metrics"]
    results["yearly"] = yearly_table(equity, df["unix_time"].to_numpy(), results["trades"], req.initial_capital,
                                     req.point_value)
    m["fitness"] = overall_fitness(m["sharpe_ratio"], m["net_profit"], len(df), m["periods_per_year"],
                                   results["yearly"], req.initial_capital)
    results["checks"] = submission_checks(m, results["yearly"], results["warnings"])
    if req.oos_pct:
        results["oos"] = split_report(equity, df["unix_time"].to_numpy(), df["timestamp"].to_numpy(), results["trades"],
                                      req.initial_capital, req.oos_pct)
    try:  # plain-language verdict over everything above (Verdict tab)
        results["verdict_inputs"] = verdict_inputs(results)
        results["verdict"] = make_verdict(results["verdict_inputs"])
    except Exception as e:
        results["verdict"] = {"error": f"Verdict failed: {e}"}

    dataset = {"filename": req.filename, "timeframe": req.timeframe,
               "start_date": req.start_date, "end_date": req.end_date}
    prov = provenance(req.strategy_code, dataset, results["settings"])
    save_run(prov, req.strategy_code, req.label, results["metrics"], quality, results["warnings"],
             equity, df["unix_time"].to_numpy(), results["trades"], parameters=signal_fn.parameters,
             daily=results["daily_equity"])
    results["run"] = {**{k: prov[k] for k in ("run_id", "code_sha256", "data", "engine_version")}, "parameters": signal_fn.parameters}

    results["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    results["total_bars"] = len(df)
    return fast_json(results)


class VerdictRequest(BaseModel):
    inputs: Dict[str, Any]
    montecarlo: Optional[Dict[str, Any]] = None


@app.post("/api/analyze/trades_ml")
def analyze_trades_ml(req: BacktestRequest):
    """Meta-labeling and trade diagnostics with the eight classic ML methods (core/result_ml.py)."""
    from backend.app.core.result_ml import trades_ml
    df, signal_fn = _prepare(req)
    try:
        signals = signal_fn(df.copy())
        results = StrategyEngine(req.settings()).run(df, signals, _intrabar(req, df))
        return trades_ml(df, results["trades"])
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/verdict")
def verdict_endpoint(req: VerdictRequest):
    """Re-judge a run once its Monte Carlo is known (inputs = result.verdict_inputs from /api/backtest/run)."""
    return make_verdict(req.inputs, req.montecarlo)


REPORT_KEYS = ("label", "dataset", "metrics", "verdict", "analytics", "confidence", "montecarlo", "theme")


@app.post("/api/report/pdf")
def report_pdf(payload: Dict[str, Any]):
    """Results-only PDF. Only whitelisted keys reach the builder: code, parameters and run ids are dropped here too."""
    from fastapi import Response
    from backend.app.core.report_pdf import build_report
    pdf = build_report({k: payload.get(k) for k in REPORT_KEYS})
    name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(payload.get("label") or "backtest"))[:60]
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="report-{name}.pdf"'})


@app.post("/api/backtest/propfirm")
def run_propfirm(req: PropFirmRequest):
    start_time = time.time()
    if req.order_size_type != "fixed":
        raise HTTPException(status_code=400, detail="Prop firm simulation needs fixed contracts (Properties > Order size type).")
    df, signal_fn = _prepare(req)
    try:
        out = StrategyEngine(req.settings()).run(df, signal_fn(df.copy()), _intrabar(req, df))
        days = days_from_equity(df["trade_day"].tolist(), out["equity"], out["equity_low"],
                                req.initial_capital, scale=1.0 / req.order_size, equity_high=out["equity_high"])
        cut = _haircut(req, df, out["equity"])
        if cut:
            days = haircut_days(days, cut["factor"])
        rules = PropRules(start_balance=req.start_balance, profit_target=req.profit_target,
                          max_drawdown=req.max_drawdown, daily_loss_limit=req.daily_loss_limit,
                          max_days=req.max_days, trail_stop_offset=req.trail_stop_offset)
        result = prop_firm_monte_carlo(days, rules, contracts=req.contracts, n_sims=req.n_sims, seed=req.seed)
        result["haircut"] = cut
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


class PropScanRequest(BacktestRequest):
    plans: List[str] = Field(min_length=1, max_length=40)
    contracts: List[Annotated[float, Field(gt=0, le=1000)]] = Field(default_factory=lambda: [1.0], min_length=1, max_length=10)
    n_sims: int = Field(default=1000, ge=10, le=5000)

    @model_validator(mode="after")
    def _bounded(self):  # plans x sizes x sims runs synchronously: keep one request under about a minute
        if len(self.plans) * len(self.contracts) * self.n_sims > 100_000:
            raise ValueError("Prop scan too large: plans x contract sizes x simulations must be at most 100,000")
        return self
    seed: int = 42


@app.get("/api/propfirm/plans")
def get_plans():
    return {"plans": [{"id": k, **{x: v[x] for x in ("firm", "name", "size", "fee", "fee_note", "max_contracts",
                                                     "source", "confidence", "rules")}} for k, v in PLANS.items()]}


@app.post("/api/backtest/propscan")
def run_propscan(req: PropScanRequest):
    start_time = time.time()
    if req.order_size_type != "fixed":
        raise HTTPException(status_code=400, detail="Prop scan needs fixed contracts (Properties > Order size type).")
    df, signal_fn = _prepare(req)
    try:
        out = StrategyEngine(req.settings()).run(df, signal_fn(df.copy()), _intrabar(req, df))
        days = days_from_equity(df["trade_day"].tolist(), out["equity"], out["equity_low"],
                                req.initial_capital, scale=1.0 / req.order_size, equity_high=out["equity_high"])
        cut = _haircut(req, df, out["equity"])
        if cut:
            days = haircut_days(days, cut["factor"])
        result = prop_scan(days, req.plans, req.contracts, n_sims=req.n_sims, seed=req.seed)
        result["haircut"] = cut
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


class PortfolioAsset(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    name: str
    initial_capital: float = Field(gt=0)
    days: List[int] = Field(min_length=1)
    equity: List[float] = Field(min_length=1)


class PortfolioRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    assets: List[PortfolioAsset] = Field(min_length=2, max_length=20)
    capital: float = Field(gt=0)
    weighting: Literal["as_backtested", "inverse_vol", "risk_parity"] = "as_backtested"
    rebalance: Literal["weekly", "monthly", "quarterly"] = "monthly"
    lookback_days: int = Field(default=60, ge=10, le=1000)
    vol_target_pct: float = Field(default=0.0, ge=0.0, le=500.0)  # annual % of capital, 0 = off
    max_multiplier: float = Field(default=3.0, gt=0.0, le=100.0)  # hard limit on one backtest's size multiple
    max_gross: float = Field(default=0.0, ge=0.0)  # limit on the sum of multipliers, 0 = off


@app.post("/api/portfolio")
def portfolio(req: PortfolioRequest):
    try:
        return combine([a.model_dump() for a in req.assets], req.capital, req.weighting, req.rebalance, req.lookback_days,
                       req.vol_target_pct, req.max_multiplier, req.max_gross)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class PortfolioRunsRequest(PortfolioRequest):
    assets: List[PortfolioAsset] = []
    capital: float = Field(default=0.0, ge=0.0)  # 0 = the first run's starting capital
    run_ids: List[str] = Field(min_length=2, max_length=20)


@app.post("/api/portfolio/runs")
def portfolio_runs(req: PortfolioRunsRequest):
    """Combine saved runs (different strategies, parameters or data) into one account."""
    assets = []
    for rid in req.run_ids:
        try:
            run = load_run(rid)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Run {rid} not found")
        if not run.get("daily"):
            raise HTTPException(status_code=400, detail=f"Run {rid} ({run['label']}) was saved before runs kept daily "
                                                        "equity. Run that backtest again, then combine.")
        assets.append({"name": f"{run['label']} · {rid[:6]}", "initial_capital": run["metrics"]["initial_capital"],
                       **run["daily"]})
    try:
        return combine(assets, req.capital or assets[0]["initial_capital"], req.weighting, req.rebalance,
                       req.lookback_days, req.vol_target_pct, req.max_multiplier, req.max_gross)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/runs")
def get_runs():
    return {"runs": list_runs()}


class DeleteRunsRequest(BaseModel):
    run_ids: List[str] = Field(min_length=1, max_length=10000)


@app.post("/api/runs/delete")
def remove_runs(req: DeleteRunsRequest):
    try:
        return {"deleted": delete_runs(req.run_ids)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/runs/compare")
def get_compare(a: str, b: str):
    try:
        return compare_runs(a, b)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")


@app.post("/api/backtest/montecarlo")
def run_montecarlo(req: MonteCarloRequest):
    start_time = time.time()
    df, signal_fn = _prepare(req)
    try:
        cut = None
        if req.haircut and req.method in TRADE_METHODS:
            base = StrategyEngine(req.settings()).run(df, signal_fn(df.copy()), _intrabar(req, df))
            cut = _haircut(req, df, base["equity"])
        result = run_monte_carlo(
            df, signal_fn, req.settings(), method=req.method, n_sims=req.n_sims, intrabar=_intrabar(req, df),
            edge_k=cut["factor"] if cut else 1.0,
            seed=req.seed, ruin_drawdown_pct=req.ruin_drawdown_pct, block_size=req.block_size,
            parallel=((req.filename, req.timeframe, req.start_date, req.end_date), req.strategy_code,
                      req.settings().to_dict()),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Monte Carlo failed: {str(e)}")
    result["haircut"] = cut
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/grid")
def run_optimize(req: OptimizeRequest):
    start_time = time.time()
    try:
        result = optimize(req.dataset(), req.strategy_code, req.settings(), req.range_dict(),
                          fitness=req.fit(), min_trades=req.min_trades, holdout_pct=req.holdout_pct,
                          max_evals=req.max_evals)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/sensitivity")
def run_sensitivity(req: OptimizeRequest):
    start_time = time.time()
    df, signal_fn = _prepare(req)
    try:
        result = {
            "neighborhood": sensitivity(req.dataset(), req.strategy_code, req.settings(), req.steps, req.n)
            if req.steps else None,
            "execution": execution_stress(df, signal_fn, req.settings(), _intrabar(req, df)),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/walkforward")
def run_walkforward(req: OptimizeRequest):
    start_time = time.time()
    cfg = WalkForwardConfig(is_days=req.is_days, oos_days=req.oos_days, anchored=req.anchored,
                            fitness=req.fit(), min_is_trades=req.min_trades,
                            criteria=RobustnessCriteria(**req.criteria.model_dump()))
    try:
        result = walk_forward(req.dataset(), req.strategy_code, req.settings(), req.range_dict(), cfg)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/wfm")
def run_wfm(req: OptimizeRequest):
    start_time = time.time()
    cfg = WalkForwardConfig(fitness=req.fit(), min_is_trades=req.min_trades,
                            criteria=RobustnessCriteria(**req.criteria.model_dump()))
    try:
        result = walk_forward_matrix(req.dataset(), req.strategy_code, req.settings(), req.range_dict(), cfg,
                                     sorted(set(req.wfm_runs)), sorted(set(req.wfm_oos)))
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/stress")
def run_stress(req: OptimizeRequest):
    """Execution / parameter Monte Carlo, top-winner removal and the best-of-N random benchmark, on one fixed setting."""
    start_time = time.time()
    df, signal_fn = _prepare(req)
    s = req.settings()
    intrabar = _intrabar(req, df)
    try:
        signals = signal_fn(df.copy())
        base = StrategyEngine(s).run(df, signals, intrabar)
        n_random = req.n_random or max(1, int(round(trials.peek(req.strategy_code, req.dataset())["effective"])))
        result = {
            "execution_mc": execution_mc(df, signal_fn, s, sims=req.sims, cost_max=req.cost_max, jitter=req.jitter,
                                         skip_p=req.skip_p, intrabar=intrabar, jitter_keys=req.fitted_keys()),
            "trade_removal": trade_removal(base["trades"], s.order_size_type == "percent_of_equity", s.initial_capital),
            "best_of_random": best_of_n(random_entries(df, signals, base["trades"], s.to_dict(), sims=req.reps,
                                                       intrabar=intrabar), n_random),
        }
        result["edge_evidence"] = edge_evidence(base["equity"], df["trade_day"].to_numpy(), s.initial_capital,
                                                n_random, result["best_of_random"])
        conf = _confidence(req, df, base["equity"])
        k = edge_factor(conf) if conf else 1.0
        result["forecast"] = live_forecast(daily_pnl(base["equity"], df["trade_day"].to_numpy(), s.initial_capital), k)
        if result["forecast"]:
            result["forecast"]["haircut_sharpe"] = conf.get("haircut_sharpe") if conf else None
            result["forecast"]["backtest_sharpe"] = conf.get("sharpe") if conf else None
            result["forecast"]["sharpe_lo"] = conf.get("sharpe_lo") if conf else None
            result["forecast"]["eta"] = conf.get("eta") if conf else None
        result.update({
            "fill_coverage": base["metrics"].get("fill_coverage"),
        })
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/news")
def run_news(req: OptimizeRequest):
    start_time = time.time()
    try:
        result = news_search(req.dataset(), req.strategy_code, req.settings(), req.events, fitness=req.fit(),
                             min_trades=req.min_trades, holdout_pct=req.holdout_pct)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/stoptarget")
def run_stoptarget(req: OptimizeRequest):
    start_time = time.time()
    try:
        result = stop_target_grid(req.dataset(), req.strategy_code, req.settings(), req.stops, req.targets,
                                  holdout_pct=req.holdout_pct)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/multiasset")
def run_multiasset(req: OptimizeRequest):
    start_time = time.time()
    files = [req.filename] + [f for f in req.files if f != req.filename]
    try:
        result = multi_asset(files, req.strategy_code, req.settings(), req.range_dict(), req.timeframe,
                             req.start_date, req.end_date, req.fit(), req.min_trades, req.plateau_frac)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/robustness")
def run_robustness(req: OptimizeRequest):
    start_time = time.time()
    try:
        result = validate(req.filename, req.timeframe, req.start_date, req.end_date, req.strategy_code,
                          req.settings(), req.min_trades, req.lockbox_start or None, jitter_keys=req.fitted_keys())
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except (KeyError, TypeError, IndexError, AttributeError, ZeroDivisionError, NameError) as e:
        raise HTTPException(status_code=400, detail=f"Runtime Error in strategy code: {type(e).__name__}: {e}")
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/signallab")
def run_signallab(req: OptimizeRequest):
    start_time = time.time()
    try:
        df = load_dataset(req.filename, req.fine_timeframe, req.start_date, req.end_date)
        s = req.settings().to_dict()
        result = scan(df, s["tick_size"], cost_in_ticks(s, float(df["close"].median()), df))
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["timeframe"] = req.fine_timeframe
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


@app.post("/api/optimize/overlay")
def run_overlay(req: OptimizeRequest):
    start_time = time.time()
    try:
        result = overlay_search(req.filename, req.timeframe, req.start_date, req.end_date, req.strategy_code, req.settings(),
                        req.fine_timeframe, holdout_pct=req.holdout_pct)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    result["execution_time_ms"] = round((time.time() - start_time) * 1000, 2)
    return result


UI_STATE_PATH = os.path.join(DATA_DIR, "ui_state.json")


@app.get("/api/ui-state")
def get_ui_state():
    """Page settings (Properties, event days, compare list, last code and data selection) shared by every browser."""
    try:
        with open(UI_STATE_PATH) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


@app.put("/api/ui-state")
def put_ui_state(state: Dict[str, str]):
    state = {k: v for k, v in state.items() if k.startswith("bf.") and len(v) < 2_000_000}
    tmp = f"{UI_STATE_PATH}.{threading.get_ident()}.tmp"  # per thread: concurrent saves do not collide
    with open(tmp, "w") as fh:
        json.dump(state, fh)
    os.replace(tmp, UI_STATE_PATH)
    return {"ok": True}


@app.post("/api/optimize/trials/reset")
def reset_trials(req: OptimizeRequest):
    """Start the trial count for this strategy + data selection from zero (e.g. after a genuinely new idea)."""
    trials.reset(req.strategy_code, req.dataset())
    return {"ok": True}


# ---------------------------------------------------------------- background jobs
# ponytail: in-memory registry, jobs are lost on restart; persist to data/jobs if that ever matters.
JOBS: Dict[str, Dict[str, Any]] = {}
JOB_POOL = ThreadPoolExecutor(max_workers=2)
JOB_TARGETS = {"grid": run_optimize, "walkforward": run_walkforward, "sensitivity": run_sensitivity, "news": run_news,
               "stoptarget": run_stoptarget, "multiasset": run_multiasset, "robustness": run_robustness,
               "signallab": run_signallab, "overlay": run_overlay, "wfm": run_wfm,
               "stress": run_stress}
MAX_FINISHED_JOBS = 20  # results can be large: keep only the latest


def _prune_jobs() -> None:
    finished = sorted((j for j in JOBS.values() if j.get("finished_at") is not None), key=lambda j: j["finished_at"])
    for job in finished[:-MAX_FINISHED_JOBS]:
        JOBS.pop(job["job_id"], None)


def _run_job(job_id: str, kind: str, req: OptimizeRequest) -> None:
    try:
        result = JOB_TARGETS[kind](req)
        try:
            json.dumps(result, allow_nan=False, default=_np_default)  # fail here with a message, not on every poll
        except (ValueError, TypeError) as e:
            raise RuntimeError(f"The result is not valid JSON: {e}")
        JOBS[job_id].update(status="done", result=result)
    except HTTPException as e:
        JOBS[job_id].update(status="error", error=str(e.detail))
    except Exception as e:  # keep the job record instead of losing the failure in a thread
        JOBS[job_id].update(status="error", error=f"{type(e).__name__}: {e}")
    JOBS[job_id]["finished_at"] = time.time()
    _prune_jobs()


@app.post("/api/jobs/{kind}")
def submit_job(kind: str, req: OptimizeRequest):
    if kind not in JOB_TARGETS:
        raise HTTPException(status_code=404, detail=f"Unknown job kind {kind!r}")
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"job_id": job_id, "kind": kind, "status": "running", "started_at": time.time()}
    JOB_POOL.submit(_run_job, job_id, kind, req)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    end = job.get("finished_at") or time.time()
    return fast_json({**job, "elapsed_s": round(end - job["started_at"], 1)})


# ---------- Order flow: optional local module, not part of this repository ----------
import sys
_OF = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../atas_orderflow"))
if os.path.isdir(_OF):
    sys.path.insert(0, _OF)
    from orderflow_api import router as orderflow_router  # noqa: E402
    app.include_router(orderflow_router)

from backend.app.gacha import router as gacha_router  # noqa: E402  strategy gacha: /gacha
app.include_router(gacha_router)


# Frontend
frontend_static = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../frontend"))


def _page(name: str) -> HTMLResponse:
    # Version each asset URL by its modification time: an edited file gets a new URL,
    # so a browser can never keep running a stale app.js or style.css.
    with open(os.path.join(frontend_static, name), encoding="utf-8") as fh:
        html = fh.read()
    html = re.sub(r'(/static/((?:js|css)/[\w.-]+))"',
                  lambda m: f'{m.group(1)}?v={int(os.path.getmtime(os.path.join(frontend_static, m.group(2))))}"', html)
    return HTMLResponse(html)


@app.get("/")
def serve_launcher():
    return _page("launcher.html")


@app.get("/test")
def serve_index():
    return _page("index.html")


@app.get("/dev")
def serve_lab():
    return _page("lab.html")


app.mount("/static", StaticFiles(directory=frontend_static), name="static")
