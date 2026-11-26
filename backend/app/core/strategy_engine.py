"""Bar-by-bar strategy engine with TradingView-style strategy properties.

Signals stay vectorized (generate_signals returns one value per bar); order
execution, sizing, costs and protective exits are simulated bar by bar.
"""
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.core.metrics import calculate_report


def wilder_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int) -> np.ndarray:
    """Average True Range, Wilder smoothing: seed = mean of the first n true ranges, then
    ATR_i = (ATR_{i-1} * (n - 1) + TR_i) / n. NaN until n bars exist."""
    tr = h - l
    tr[1:] = np.maximum(tr[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    out = np.full(len(h), np.nan)
    if n < 1 or len(h) < n:
        return out
    a = float(tr[:n].mean())
    out[n - 1] = a
    for i in range(n, len(h)):
        a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


@dataclass
class StrategySettings:
    initial_capital: float = 10000.0
    order_size_type: str = "percent_of_equity"  # percent_of_equity | cash | fixed | risk_usd (order_size = $ lost at the stop)
    order_size: float = 100.0  # % of equity, cash amount, or units — per entry
    pyramiding: int = 1  # max stacked entries in one direction
    commission_type: str = "percent"  # percent | cash_per_order | cash_per_contract
    commission_value: float = 0.05  # 0.05 = 0.05% when commission_type is percent
    slippage_type: str = "percent"  # percent | ticks | range (% of the previous bar's range) | impact (Y x daily sigma x sqrt(Q / ADV))
    slippage_value: float = 0.02
    tick_size: float = 0.01
    process_orders_on_close: bool = False  # False: fill on next bar open
    direction: str = "long_only"  # long_only | long_short | short_only
    stop_loss_pct: float = 0.0  # 0 disables
    take_profit_pct: float = 0.0
    trailing_stop_pct: float = 0.0
    stop_basis: str = "price"  # price: % of entry price | capital: % of initial capital ($ per entry) | points | atr: x ATR
    atr_period: int = 14  # Wilder ATR length for the "atr" basis
    risk_free_rate: float = 0.02  # annual, used by Sharpe/Sortino
    point_value: float = 1.0  # $ per 1.0 price move per unit (NQ = 20, ES = 50, GC = 100)
    min_avg_trade: Optional[float] = None  # $ per contract the avg trade must beat to cover costs
    bar_magnifier: bool = False  # resolve SL/TP/trailing on the file's finer bars (needs a resampled timeframe)
    news_before_min: float = 0.0  # economic-release blackout: minutes before each event (0 and 0 = off)
    news_after_min: float = 0.0
    news_flatten: bool = False  # also close open positions at the start of a blackout
    news_events: str = ""
    skip_event_days: str = ""  # comma-separated event ids: no trading at all on those New York trade dates  # comma-separated event ids from the events file; empty = all high-impact events
    whole_contracts: bool = False
    max_volume_pct: float = 0.0  # entries take at most this % of the average volume of the previous 20 bars (0 = off)
    flat_window: str = ""  # "HH:MM-HH:MM" New York time: no entries inside, open positions closed at its first bar
    ignore_code_exits: bool = False  # stop/target sweep: the swept Properties levels replace exits() from the code  # futures: round % / cash sizing down to whole contracts, skip if < 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


LIQUIDITY_BARS = 20  # bars behind the volume cap
LIQUIDITY_DAYS = 20  # completed sessions behind the impact model
LIQUIDITY_MIN_DAYS = 5


def add_liquidity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Causal liquidity inputs, computed on the whole history so that a window cut from it keeps them:
    liq_bar_vol: mean volume of the previous LIQUIDITY_BARS bars; liq_adv / liq_sigma: mean volume and std of the
    close-to-close change in points over the previous LIQUIDITY_DAYS completed sessions (points, not %, so
    back-adjusted series with shifted or negative prices stay valid)."""
    if "liq_bar_vol" in df.columns:
        return df
    if float(df["volume"].sum()) <= 0:
        raise ValueError("Impact slippage and the volume cap need volume; this data has none")
    out = df.copy()
    out["liq_bar_vol"] = out["volume"].rolling(LIQUIDITY_BARS, min_periods=1).mean().shift(1)
    if "trade_day" in out.columns:
        g = out.groupby("trade_day", sort=False)
        daily = pd.DataFrame({"v": g["volume"].sum(), "c": g["close"].last()})
        adv = daily["v"].rolling(LIQUIDITY_DAYS, min_periods=LIQUIDITY_MIN_DAYS).mean().shift(1)
        sigma = daily["c"].diff().rolling(LIQUIDITY_DAYS, min_periods=LIQUIDITY_MIN_DAYS).std().shift(1)
        # Before the full window exists, use every past session so far (expanding, still causal) instead of a
        # free fill; only sessions with no past session (ADV) or fewer than two past closes (sigma) stay unknown.
        adv = adv.fillna(daily["v"].expanding(1).mean().shift(1))
        sigma = sigma.fillna(daily["c"].diff().expanding(2).std().shift(1))
        out["liq_adv"] = out["trade_day"].map(adv)
        out["liq_sigma"] = out["trade_day"].map(sigma)
    else:
        out["liq_adv"] = out["liq_sigma"] = np.nan
    return out


FF_MIN_RUN = 16  # call the numba fast path only when at least this many bars can be quiet


@dataclass
class _Lot:
    side: int  # +1 long, -1 short
    qty: float
    entry_price: float
    entry_bar: int
    entry_fee: float
    equity_at_entry: float
    high_water: float
    low_water: float
    levels: Optional[Tuple[Optional[float], Optional[float]]] = None  # (stop, target): fixed for the lot's life


class StrategyEngine:
    use_fast_path = True  # numba fast-forward over quiet bars (bit-identical; False = pure Python, for checks)

    def __init__(self, settings: Optional[StrategySettings] = None):
        self.s = settings or StrategySettings()
        if self.s.pyramiding < 1:
            raise ValueError("pyramiding must be >= 1")

    # ------------------------------------------------------------------ costs
    def _slip(self, price: float, i: int = 0, qty: float = 0.0) -> float:
        kind = self.s.slippage_type
        if kind == "ticks":
            return self.s.slippage_value * self.s.tick_size
        if kind == "percent":
            x = price * self.s.slippage_value / 100.0
        elif kind == "range":  # only the completed bar before this one: a fill cannot know this bar's range
            x = self.s.slippage_value / 100.0 * (self.h[i - 1] - self.l[i - 1]) if i > 0 else 0.0
        else:  # impact: square-root law, in points
            sigma, adv = self.liq_sigma[i], self.liq_adv[i]
            if not (sigma == sigma and adv > 0):  # no history yet
                self.slip_unknown += 1
                return 0.0
            x = self.s.slippage_value * sigma * np.sqrt(qty / adv)
        tick = self.s.tick_size
        return float(np.ceil(x / tick - 1e-9) * tick) if tick > 0 else float(x)  # fills happen on the tick grid

    def _unit_qty(self, equity: float, unit_value: float) -> float:
        if self.s.order_size_type == "cash":
            qty = self.s.order_size / unit_value
        elif self.s.order_size_type == "fixed":
            qty = self.s.order_size
        else:
            qty = equity * self.s.order_size / 100.0 / unit_value
        return float(np.floor(qty + 1e-9)) if self.s.whole_contracts else qty

    def _commission(self, qty: float, price: float) -> float:
        t, v = self.s.commission_type, self.s.commission_value
        if t == "cash_per_order":
            return v
        if t == "cash_per_contract":
            return v * qty
        return qty * price * self.s.point_value * v / 100.0

    def _stop_points(self, i: int) -> float:
        """Stop distance in points known when an entry at bar i is ordered (points, or x ATR of the last completed bar)."""
        ex = self.exits or {}
        basis = ex.get("basis", "points") if ex else self.s.stop_basis
        v = (ex.get("long_stop") or ex.get("short_stop") or 0.0) if ex else self.s.stop_loss_pct
        if basis == "atr":
            k = i if (self.s.process_orders_on_close and not self.fills_mode) else i - 1
            atr = self.atr[k] if k >= 0 else float("nan")
            return v * atr if np.isfinite(atr) else float("nan")
        return v

    def _risk_qty(self, i: int) -> float:
        """Contracts = floor(risk / ((stop + exit slippage) x point value + round-turn fee)): every term is in points
        or $, so a back-adjustment shift of the prices changes nothing."""
        stop = self._stop_points(i)
        if not np.isfinite(stop) or stop <= 0:
            return 0.0
        tick = self.s.tick_size
        slip = self.s.slippage_value * tick if self.s.slippage_type == "ticks" else tick
        fee = 2 * self.s.commission_value if self.s.commission_type == "cash_per_contract" else 0.0
        return float(np.floor(self.s.order_size / ((stop + slip) * self.s.point_value + fee) + 1e-9))

    def _check_price_rules(self) -> None:
        """Prices <= 0 happen in back-adjusted series. Differences stay right, so fixed contracts with costs and stops
        in points or ATR are valid; anything computed as a share of the price would be silently wrong."""
        s, ex = self.s, self.exits or {}
        if s.order_size_type == "risk_usd":
            basis = ex.get("basis", "points") if ex else s.stop_basis
            if basis not in ("points", "atr") or not ((ex.get("long_stop") or ex.get("short_stop")) if ex else s.stop_loss_pct):
                raise ValueError("Order size in $ risk needs a stop in points or ATR")
        if min(self.o.min(), self.l.min(), self.c.min()) > 0:
            return
        if ex:
            pct_stops = ex.get("basis") == "price"
        else:
            pct_stops = s.stop_basis == "price" and bool(s.stop_loss_pct or s.take_profit_pct)
        if (s.order_size_type not in ("fixed", "risk_usd") or s.commission_type == "percent" or s.slippage_type == "percent"
                or s.trailing_stop_pct or pct_stops):
            raise ValueError("This data has prices <= 0 (a back-adjusted series), so rules based on a % of the price are "
                             "invalid. Use fixed contracts, commission per contract or order, slippage in ticks, and "
                             "stops in points or ATR; no trailing %.")

    def _targets(self, signals: np.ndarray) -> np.ndarray:
        p = self.s.pyramiding
        lo, hi = {"long_only": (0, p), "short_only": (-p, 0)}.get(self.s.direction, (-p, p))
        return np.clip(signals, lo, hi).astype(int)

    # ------------------------------------------------------------------ run
    def run(self, df: pd.DataFrame, raw_signals: np.ndarray, intrabar=None) -> Dict[str, Any]:
        """intrabar: optional (prices, offsets) from loader.intrabar_paths; bar i then walks
        prices[offsets[i]:offsets[i+1]] instead of the 4-point OHLC assumption."""
        n = len(df)
        if n == 0:
            raise ValueError("Dataframe is empty")
        self.exits = None if self.s.ignore_code_exits else getattr(raw_signals, "exits", None)  # per-side point exits declared by the strategy
        signals = np.nan_to_num(np.asarray(raw_signals, dtype=float), nan=0.0)  # NaN = flat (warm-up)
        if len(signals) != n:
            raise ValueError(f"Signal length {len(signals)} does not match data length {n}")
        fractional = np.flatnonzero(signals != np.round(signals))
        if len(fractional):
            i = int(fractional[0])
            raise ValueError(f"Signals must be whole numbers of entries (1 = long, -1 = short, 0 = flat); "
                             f"got {signals[i]} at bar {i}. Size positions with Properties > Order size.")

        fills = getattr(raw_signals, "fills", None)
        self.o = df["open"].to_numpy(dtype=float)
        self.h = df["high"].to_numpy(dtype=float)
        self.l = df["low"].to_numpy(dtype=float)
        self.c = df["close"].to_numpy(dtype=float)
        self.ts = df["timestamp"].astype(str).to_numpy()
        # without unix_time, derive it from the timestamps: a bar index posing as seconds would annualize every
        # metric with 31.5 million "bars" per year
        self.unix = (df["unix_time"].to_numpy(dtype=np.int64) if "unix_time" in df.columns
                     else pd.to_datetime(df["timestamp"]).to_numpy("datetime64[s]").astype(np.int64))

        self._check_price_rules()
        self.slip_unknown = self.capacity_clipped = self.exits_over_capacity = 0
        self.capacity = None
        self._cap_bar, self._cap_used = -1, 0.0
        if self.s.slippage_type == "impact" or self.s.max_volume_pct > 0:
            liq = add_liquidity_columns(df)
            self.liq_sigma, self.liq_adv = liq["liq_sigma"].to_numpy(float), liq["liq_adv"].to_numpy(float)
            if self.s.max_volume_pct > 0:  # no volume history yet = unknown liquidity = no entry
                self.capacity = np.nan_to_num(liq["liq_bar_vol"].to_numpy(float)) * self.s.max_volume_pct / 100.0

        self.intrabar = intrabar
        self.lots: List[_Lot] = []
        self.realized = float(self.s.initial_capital)  # cash after realized P&L and fees
        self.trades: List[Dict[str, Any]] = []
        self.markers: List[Dict[str, Any]] = []
        self.commission_paid = 0.0
        self.max_qty_held = 0.0
        self.skipped_entries = 0  # entry signals dropped because sizing gave less than one whole contract
        self.entry_log: List[Dict[str, Any]] = []  # every entry signal the engine refused or cut, with the reason
        self.entry_log_total = 0
        self._exit_tag = "order"  # how the next exit's price was found (see fill_coverage)
        self.fill_tags = {"intrabar": 0, "ohlc_clear": 0, "ohlc_ambiguous": 0, "gap": 0}
        self.ambiguous_delta = [0.0, 0.0]  # P&L change if each ambiguous bar had moved the other way: (worst, best)
        self._skip_target: Optional[int] = None
        self.ruined_at: Optional[str] = None  # first bar whose close equity was <= 0
        self.lock: Optional[int] = None  # after SL/TP: stay flat until the signal changes
        self.held_target = 0

        by_bar = self._check_fills(fills, n) if fills is not None else None
        self.fills_mode = by_bar is not None
        uses_atr = self.s.stop_basis == "atr" or (self.exits or {}).get("basis") == "atr"
        self.atr = wilder_atr(self.h, self.l, self.c, int(self.s.atr_period)) if uses_atr else None
        target = self._targets(signals)
        equity = np.empty(n)
        equity_low = np.empty(n)  # worst mark-to-market inside the bar, for intrabar drawdown
        equity_high = np.empty(n)  # best mark-to-market inside the bar, for intraday-trailing prop rules
        on_close = self.s.process_orders_on_close

        self.blackout = None
        if (self.s.news_before_min or self.s.news_after_min) and "utc_unix" in df.columns:
            from backend.app.data.loader import economic_events, news_blackout
            self.blackout = news_blackout(df["utc_unix"].to_numpy(), economic_events(self.s.news_events),
                                          self.s.news_before_min, self.s.news_after_min).tolist()
        self.day_skip = None
        if self.s.skip_event_days.strip() and "trade_day" in df.columns:
            from backend.app.data.loader import event_days
            days = event_days(self.s.skip_event_days)
            self.day_skip = [d in days for d in df["trade_day"].tolist()]
            # a skipped day blocks entries like a blackout and also flattens (see the loop)
            self.blackout = [a or b for a, b in zip(self.blackout or [False] * n, self.day_skip)]
        self.force_flat = None
        if self.s.flat_window.strip():
            from backend.app.core.session_calendar import in_window, last_bar_of_session
            self.force_flat = (in_window(df["timestamp"], self.s.flat_window)
                               | last_bar_of_session(df["timestamp"])).tolist()
            self.blackout = [a or b for a, b in zip(self.blackout or [False] * n, self.force_flat)]
        self.news_blocked = 0  # entries refused because the bar is inside a news blackout
        tgt = target.tolist()  # plain ints: much cheaper to index than numpy scalars
        c_list, h_list, l_list = self.c.tolist(), self.h.tolist(), self.l.tolist()
        pv = self.s.point_value
        entered_inside = on_close or by_bar is not None  # a lot opened inside the bar has not lived its extremes
        blackout = self.blackout
        no_exits = not (self.s.stop_loss_pct / 100.0 or self.s.take_profit_pct / 100.0
                        or self.s.trailing_stop_pct / 100.0 or self.exits)
        ff = self._fast_path_setup(n, target, by_bar, no_exits, equity, equity_low, equity_high)
        if ff is not None:
            # bars until the order target (or the next explicit fill) changes: the fast path is only worth
            # calling when that run is long; on choppy signals the Python step is cheaper than the call
            horizon = ff["horizon"]
            lag = 0 if (on_close or by_bar is not None) else 1
        skip_to = ff_from = 0
        for i in range(n):
            if i < skip_to:
                continue  # already done by the fast path
            if (ff is not None and i >= ff_from and horizon[max(i - lag, 0)] - i >= FF_MIN_RUN
                    and not (blackout and blackout[i])
                    and (lag == 0 and by_bar is not None or i < lag or (tgt[i - lag] == (
                        (self.lots[0].side * len(self.lots) if self.lots else 0) if self.lock is None else self.lock)))):
                j = self._fast_forward(i, ff)
                if j > i:  # bars i..j-1 were quiet; bar j (if any) needs the full step below
                    skip_to, ff_from = j, j + 1
                    continue
                ff_from = i + 1
            if self.blackout and self.blackout[i] and self.lots and (
                    self.s.news_flatten or (self.day_skip and self.day_skip[i]) or (self.force_flat and self.force_flat[i])):
                reason = ("Session flat" if self.force_flat and self.force_flat[i] else
                          "Event day" if self.day_skip and self.day_skip[i] else "News")
                self._close_lots(i, len(self.lots), self.o[i], reason, market=True)  # flat at the bar's open
            if by_bar is not None:  # explicit fills from the strategy: execute exactly those, in order
                for pos, price, reason in by_bar.get(i, ()):
                    self._rebalance(i, pos, price, reason or None, market=reason.upper() != "TP")
                for lot in self.lots:  # MAE/MFE: a lot opened inside this bar only counts from the next bar
                    if lot.entry_bar != i:
                        lot.high_water, lot.low_water = max(lot.high_water, self.h[i]), min(lot.low_water, self.l[i])
            else:
                if not on_close and i > 0:
                    d = tgt[i - 1]  # inlined _rebalance_fast: most bars change nothing
                    if self.lock is None and not (blackout and blackout[i]) and d == (
                            self.lots[0].side * len(self.lots) if self.lots else 0):
                        self.held_target = d
                        self._skip_target = None
                    else:
                        self._rebalance(i, d, self.o[i])
                if self.lots:
                    if no_exits:  # inlined _protective_exits when nothing can trigger: only track MAE / MFE
                        h, low = self.h[i], self.l[i]
                        for lot in self.lots:
                            if not (on_close and lot.entry_bar == i):
                                lot.high_water, lot.low_water = max(lot.high_water, h), min(lot.low_water, low)
                    else:
                        self._protective_exits(i)
                if on_close:
                    self._rebalance_fast(i, tgt[i], self.c[i])
            if not self.lots:  # flat bar: nothing open, equity is the realized cash (same value as the sums below)
                equity[i] = equity_low[i] = equity_high[i] = self.realized
                if self.realized <= 0 and self.ruined_at is None:
                    self.ruined_at = str(self.ts[i])
                continue
            # One pass over the lots for close, worst and best mark-to-market. Same expression and summation
            # order as _lot_pnl / sum(), so the numbers are bit-identical to computing them separately.
            ci, hi, li = c_list[i], h_list[i], l_list[i]
            u_close = u_low = u_high = 0
            for lot in self.lots:
                q = lot.side * lot.qty
                u_close += q * (ci - lot.entry_price) * pv
                if lot.entry_bar == i and entered_inside:
                    worst = best = ci
                elif lot.side > 0:
                    worst, best = li, hi
                else:
                    worst, best = hi, li
                u_low += q * (worst - lot.entry_price) * pv
                u_high += q * (best - lot.entry_price) * pv
            equity[i] = self.realized + u_close
            if equity[i] <= 0 and self.ruined_at is None:
                self.ruined_at = str(self.ts[i])
            equity_low[i] = min(equity[i], self.realized + u_low)
            equity_high[i] = max(equity[i], self.realized + u_high)

        open_trades = [self._trade_record(lot, n - 1, self.c[n - 1], 0.0, "open", is_open=True) for lot in self.lots]

        report = calculate_report(
            equity=equity,
            trades=self.trades,
            open_trades=open_trades,
            closes=self.c,
            unix_times=self.unix,
            initial_capital=self.s.initial_capital,
            commission_paid=self.commission_paid,
            max_qty_held=self.max_qty_held,
            risk_free_rate=self.s.risk_free_rate,
            min_avg_trade=self.s.min_avg_trade,
            equity_low=equity_low,
        )

        report["skipped_entries"] = self.skipped_entries
        prot = sum(self.fill_tags.values())
        closed_pnl = sum(t["pnl"] for t in self.trades)
        report["fill_coverage"] = {
            "protective_exits": prot, **self.fill_tags,
            # share of stop / target exits whose order inside the bar is known (finer data, a gap, or one level only)
            "resolved_pct": round(100.0 * (prot - self.fill_tags["ohlc_ambiguous"]) / prot, 2) if prot else None,
            "ambiguous_pnl_low": round(closed_pnl + self.ambiguous_delta[0], 2),
            "ambiguous_pnl_high": round(closed_pnl + self.ambiguous_delta[1], 2),
        }
        report["entry_log"] = self.entry_log
        report["entry_log_total"] = self.entry_log_total
        report["capacity_clipped_entries"] = self.capacity_clipped
        report["exits_over_capacity"] = self.exits_over_capacity
        report["fills_without_impact_history"] = self.slip_unknown
        report["ruined_at"] = self.ruined_at
        report["news_blocked_entries"] = self.news_blocked
        report["fill_order_violations"] = getattr(self, "fill_order_violations", 0) if by_bar is not None else 0
        return {
            "equity": equity,
            "equity_low": equity_low,
            "equity_high": equity_high,
            "markers": self.markers,
            "trades": self.trades + open_trades,
            "metrics": report,
            "settings": self.s.to_dict(),
        }

    # ------------------------------------------------------------------ numba fast path
    def _fast_path_setup(self, n, target, by_bar, no_exits, equity, equity_low, equity_high):
        from backend.app.core import fastpath
        if not self.use_fast_path or fastpath.fast_forward is None:
            return None
        fill_bar = np.zeros(n, dtype=np.bool_)
        if by_bar is not None:
            fill_bar[list(by_bar)] = True
        prices, offsets = self.intrabar if self.intrabar is not None else (np.zeros(0), np.zeros(n + 1, dtype=np.int64))
        tgt = np.asarray(target, dtype=np.int64)
        if by_bar is not None:
            events = np.flatnonzero(fill_bar)
        else:
            events = np.flatnonzero(tgt[1:] != tgt[:-1]) + 1  # bars whose target differs from the bar before
        # horizon[k]: first event bar after k (n if none), shifted by the next-bar-open lag in run()
        nxt = np.searchsorted(events, np.arange(n), side="right")
        horizon = np.where(nxt < len(events), events[np.minimum(nxt, max(len(events) - 1, 0))] if len(events) else n, n)
        if by_bar is None and not self.s.process_orders_on_close:
            horizon = horizon + 1  # target set on bar k is acted on at bar k + 1
        return dict(
            fn=fastpath.fast_forward, n=n, fills_mode=by_bar is not None, on_close=bool(self.s.process_orders_on_close),
            tgt=tgt, horizon=horizon.tolist(), o=self.o, h=self.h, l=self.l, c=self.c,
            blackout=np.asarray(self.blackout, dtype=np.bool_) if self.blackout else np.zeros(n, dtype=np.bool_),
            fill_bar=fill_bar, no_exits=bool(no_exits), use_path=self.intrabar is not None,
            prices=np.asarray(prices, dtype=np.float64), offsets=np.asarray(offsets, dtype=np.int64),
            sl=self.s.stop_loss_pct / 100.0, tp=self.s.take_profit_pct / 100.0, tr=self.s.trailing_stop_pct / 100.0,
            equity=equity, equity_low=equity_low, equity_high=equity_high)

    def _fast_forward(self, i: int, f: Dict[str, Any]) -> int:
        """Hand the quiet bars from i to the numba kernel, then copy its state back into the lots."""
        lots = self.lots
        nl = len(lots)
        side = np.array([lot.side for lot in lots], dtype=np.float64)
        qty = np.array([lot.qty for lot in lots], dtype=np.float64)
        entry = np.array([lot.entry_price for lot in lots], dtype=np.float64)
        hw = np.array([lot.high_water for lot in lots], dtype=np.float64)
        lw = np.array([lot.low_water for lot in lots], dtype=np.float64)
        fixed, target = np.zeros(nl), np.zeros(nl)
        has_fixed, has_target = np.zeros(nl, dtype=np.bool_), np.zeros(nl, dtype=np.bool_)
        if not (f["no_exits"] or f["fills_mode"]):
            self._bar = i
            for k, lot in enumerate(lots):
                a, b = self._levels(lot, f["sl"], f["tp"])
                if lot.levels is None:  # ATR still warming up: the level appears later, so step bar by bar
                    return i
                if a is not None:
                    fixed[k], has_fixed[k] = a, True
                if b is not None:
                    target[k], has_target[k] = b, True
        cur = lots[0].side * nl if lots else 0
        j, ruined, last_d, have_d = f["fn"](
            i, f["n"], f["fills_mode"], f["on_close"], f["tgt"], f["o"], f["h"], f["l"], f["c"], f["blackout"],
            f["fill_bar"], side, qty, entry, hw, lw, fixed, has_fixed, target, has_target,
            cur, self.lock is not None, self.lock or 0, float(self.realized), float(self.s.point_value), f["tr"],
            float(self.s.tick_size), f["no_exits"], f["use_path"], f["prices"], f["offsets"],
            f["equity"], f["equity_low"], f["equity_high"])
        if j > i:
            for k, lot in enumerate(lots):
                lot.high_water, lot.low_water = float(hw[k]), float(lw[k])
            if have_d:
                self.held_target = int(last_d)
                self._skip_target = None
            if ruined >= 0 and self.ruined_at is None:
                self.ruined_at = str(self.ts[ruined])
        return int(j)

    # ------------------------------------------------------------------ orders
    def _lot_pnl(self, lot: _Lot, price: float) -> float:
        return lot.side * lot.qty * (price - lot.entry_price) * self.s.point_value

    def _unrealized(self, price: float) -> float:
        return sum(self._lot_pnl(lot, price) for lot in self.lots)

    def _check_fills(self, fills, n: int) -> Dict[int, List[Tuple[int, float, str]]]:
        """Every fill must sit on a real bar inside that bar's range: no fills at prices that never traded."""
        by_bar: Dict[int, List[Tuple[int, float, str]]] = {}
        last = -1
        p = max(1, int(self.s.pyramiding))
        lo, hi = {"long_only": (0, p), "short_only": (-p, 0)}.get(self.s.direction, (-p, p))  # same rule as _targets
        for bar, pos, price, reason in fills:
            if not 0 <= bar < n:
                raise ValueError(f"fill() at bar {bar} is outside the data (0..{n - 1})")
            if bar < last:
                raise ValueError(f"fill() calls must be in time order (bar {bar} after bar {last})")
            tol = 1e-9 * max(1.0, abs(price))
            if not (self.l[bar] - tol <= price <= self.h[bar] + tol):
                raise ValueError(f"fill() at bar {bar} ({self.ts[bar]}) price {price} is outside that bar's range "
                                 f"{self.l[bar]}..{self.h[bar]}; it could never have been filled")
            last = bar
            by_bar.setdefault(bar, []).append((int(np.clip(pos, lo, hi)), float(price), reason))
        self.fill_order_violations = self._check_fill_order(by_bar) if self.intrabar is not None else 0
        return by_bar

    def _check_fill_order(self, by_bar) -> int:
        """Bars whose fills cannot happen in the coded order along the finer price path (bar magnifier):
        each fill must be touched at or after the point where the previous fill in that bar was touched."""
        prices, offsets = self.intrabar
        bad = 0
        for i, events in by_bar.items():
            path = prices[offsets[i]:offsets[i + 1]]
            if len(events) < 2 or len(path) == 0:
                continue
            k, pos = 0, 0.0  # segment index and fraction along it of the previous fill
            for _, price, _ in events:
                tol = 1e-9 * max(1.0, abs(price))
                hit = None
                for j in range(k, len(path)):
                    a, b = path[max(j - 1, 0)], path[j]  # segment j runs a -> b (j = 0 is the open point)
                    if not min(a, b) - tol <= price <= max(a, b) + tol:
                        continue
                    t = 0.0 if a == b else (price - a) / (b - a)
                    if j > k or t >= pos - 1e-9:
                        hit = (j, t)
                        break
                if hit is None:
                    bad += 1
                    break
                k, pos = hit
        return bad

    ENTRY_LOG_MAX = 1000  # rows kept; entry_log_total still counts every refusal

    def _log_entry(self, i: int, desired: int, reason: str) -> None:
        self.entry_log_total += 1
        if len(self.entry_log) < self.ENTRY_LOG_MAX:
            self.entry_log.append({"time": self.ts[i], "bar": int(i), "desired": int(desired), "reason": reason})

    def _rebalance_fast(self, i: int, desired: int, price: float) -> None:
        """Same as _rebalance, minus the call chain when nothing changes (the common case on most bars)."""
        if self.lock is None and not (self.blackout and self.blackout[i]):
            cur = self.lots[0].side * len(self.lots) if self.lots else 0
            if desired == cur:
                self.held_target = desired
                self._skip_target = None
                return
        self._rebalance(i, desired, price)

    def _rebalance(self, i: int, desired: int, price: float, reason: Optional[str] = None,
                   market: bool = True) -> None:
        side = self.lots[0].side if self.lots else 0
        cur = side * len(self.lots)
        self.held_target = desired
        if self.lock is not None:
            if desired == self.lock:
                desired = cur  # stopped-out entries are not re-added until the signal changes
            else:
                self.lock = None
        if self.blackout and self.blackout[i]:  # news blackout: exits allowed, no new or added exposure
            flatten = self.s.news_flatten or (self.day_skip and self.day_skip[i])
            allowed = 0 if (flatten or desired * cur < 0) else (cur if abs(desired) > abs(cur) else desired)
            if allowed != desired:
                self.news_blocked += 1
                self._log_entry(i, desired, "event day" if self.day_skip and self.day_skip[i] else "news blackout")
                desired = allowed
        if desired == cur:
            self._skip_target = None
            return

        if cur != 0 and (desired == 0 or np.sign(desired) != side):
            self._close_lots(i, len(self.lots), price, reason or ("Reverse" if desired != 0 else "Close"), market=market)
        elif cur != 0 and abs(desired) < abs(cur):
            self._close_lots(i, abs(cur) - abs(desired), price, reason or "Reduce", market=market)

        held = len(self.lots)
        if desired != 0 and abs(desired) > held:
            opened = self._open_lots(i, int(np.sign(desired)), abs(desired) - held, price, adding=held > 0)
            solvent = self.realized + self._unrealized(price) > 0  # a wiped-out account is not a sizing skip
            if opened == 0 and solvent and self._skip_target != desired:  # count each skipped signal once
                self.skipped_entries += 1
                self._log_entry(i, desired, "size below one contract")
            self._skip_target = desired if opened == 0 else None

    def _open_lots(self, i: int, side: int, count: int, price: float, adding: bool) -> int:
        if self.s.slippage_type == "impact":  # size the slippage on the order before it moves the price
            est = self._unit_qty(self.realized + self._unrealized(price), price * self.s.point_value) if price > 0 else 0.0
            fill = price + side * self._slip(price, i, count * max(est, 0.0))
        else:
            fill = price + side * self._slip(price, i)
        if fill <= 0 and self.s.order_size_type not in ("fixed", "risk_usd"):  # sizing divides by the price
            return 0
        opened = 0
        for _ in range(count):
            equity = self.realized + self._unrealized(price)
            if equity <= 0:
                return opened  # account wiped out: reported as ruined_at, not as a sizing skip
            qty = self._risk_qty(i) if self.s.order_size_type == "risk_usd" else self._unit_qty(equity, fill * self.s.point_value)
            if self.capacity is not None and qty > 0:
                if self._cap_bar != i:
                    self._cap_bar, self._cap_used = i, 0.0
                room = self.capacity[i] - self._cap_used
                if qty > room:
                    qty = float(np.floor(room + 1e-9)) if self.s.whole_contracts else max(room, 0.0)
                    self.capacity_clipped += 1
                    self._log_entry(i, side * count, f"volume cap: lot cut to {max(qty, 0.0):g} contracts")
                self._cap_used += max(qty, 0.0)
            if qty <= 0:
                break
            fee = 0.0 if self.s.commission_type == "cash_per_order" else self._commission(qty, fill)  # per order: charged once below
            self.realized -= fee
            self.commission_paid += fee
            self.lots.append(_Lot(side, qty, fill, i, fee, equity, fill, fill))
            opened += 1
        if opened == 0:
            return 0
        if self.s.commission_type == "cash_per_order":  # one entry order, however many lots it opens: one fee, split over its lots
            fee = self.s.commission_value
            self.realized -= fee
            self.commission_paid += fee
            for lot in self.lots[-opened:]:
                lot.entry_fee = fee / opened
        self.max_qty_held = max(self.max_qty_held, sum(lot.qty for lot in self.lots))
        label = ("Add " if adding else "") + ("Long" if side > 0 else "Short")
        self.markers.append({
            "time": int(self.unix[i]),
            "position": "belowBar" if side > 0 else "aboveBar",
            "color": "#10b981" if side > 0 else "#f59e0b",
            "shape": "arrowUp" if side > 0 else "arrowDown",
            "text": label if opened == 1 else f"{label} x{opened}",
        })
        return opened

    def _close_lots(self, i: int, count: int, price: float, reason: str, market: bool) -> None:
        net_total = 0.0
        side = self.lots[0].side
        n_close = min(count, len(self.lots))
        # one order closes these lots together: the square-root impact is sized on the whole order, as on entry
        order_qty = sum(lot.qty for lot in self.lots[:n_close])
        fill = price - side * self._slip(price, i, order_qty) if market else price
        for _ in range(n_close):
            lot = self.lots.pop(0)  # FIFO
            if self.capacity is not None and lot.qty > self.capacity[i]:
                self.exits_over_capacity += 1  # an exit always fills: flagged, never left open
            lot.high_water, lot.low_water = max(lot.high_water, price), min(lot.low_water, price)
            fee = self.s.commission_value / n_close if self.s.commission_type == "cash_per_order" else self._commission(lot.qty, fill)
            gross = lot.side * lot.qty * (fill - lot.entry_price) * self.s.point_value
            self.realized += gross - fee
            self.commission_paid += fee
            record = self._trade_record(lot, i, fill, fee, reason)
            self.trades.append(record)
            net_total += record["pnl"]
        self.markers.append({
            "time": int(self.unix[i]),
            "position": "aboveBar" if side > 0 else "belowBar",
            "color": "#ef4444" if net_total < 0 else "#22c55e",
            "shape": "arrowDown" if side > 0 else "arrowUp",
            "text": f"{reason} ({net_total:+.0f})",
        })

    def _trade_record(self, lot: _Lot, i: int, exit_price: float, exit_fee: float,
                      reason: str, is_open: bool = False) -> Dict[str, Any]:
        pv = self.s.point_value
        gross = lot.side * lot.qty * (exit_price - lot.entry_price) * pv
        net = gross - lot.entry_fee - exit_fee
        notional = abs(lot.entry_price) * lot.qty * pv
        pct = lambda x: round(float(x / abs(lot.entry_price) * 100.0), 3) if lot.entry_price else 0.0
        if lot.side > 0:
            mae, mfe = lot.low_water - lot.entry_price, lot.high_water - lot.entry_price
        else:
            mae, mfe = lot.entry_price - lot.high_water, lot.entry_price - lot.low_water
        return {
            "id": len(self.trades) + 1,
            "side": "BUY" if lot.side > 0 else "SHORT",
            "qty": round(float(lot.qty), 6),
            "entry_time": self.ts[lot.entry_bar],
            "entry_unix": int(self.unix[lot.entry_bar]),
            "entry_price": round(float(lot.entry_price), 8),
            "exit_time": self.ts[i],
            "exit_unix": int(self.unix[i]),
            "exit_price": round(float(exit_price), 8),
            "exit_reason": reason,
            "exit_fill": "open" if is_open else self._exit_tag,
            "duration_bars": int(i - lot.entry_bar),
            "commission": round(float(lot.entry_fee + exit_fee), 4),
            "pnl": round(float(net), 2),
            "pnl_pct": round(float(net / notional * 100.0), 3) if notional else 0.0,
            "return_on_equity_pct": round(float(net / lot.equity_at_entry * 100.0), 4),
            "mae": round(float(min(mae, 0.0) * lot.qty * pv), 2),
            "mae_pct": pct(min(mae, 0.0)),
            "mfe": round(float(max(mfe, 0.0) * lot.qty * pv), 2),
            "mfe_pct": pct(max(mfe, 0.0)),
            "open": is_open,
        }

    # ------------------------------------------------------------------ SL / TP / trailing
    def _protective_exits(self, i: int) -> None:
        """Walk the bar along TradingView's standard OHLC path assumption:
        open -> nearer extreme -> farther extreme -> close."""
        o, h, l, c = self.o[i], self.h[i], self.l[i], self.c[i]
        sl, tp, tr = self.s.stop_loss_pct / 100.0, self.s.take_profit_pct / 100.0, self.s.trailing_stop_pct / 100.0
        path = None
        from_intrabar = False
        if not (sl or tp or tr or self.exits):
            for lot in self.lots:
                if not (self.s.process_orders_on_close and lot.entry_bar == i):
                    lot.high_water, lot.low_water = max(lot.high_water, h), min(lot.low_water, l)
            return
        if self.intrabar is not None:
            prices, offsets = self.intrabar
            path = prices[offsets[i]:offsets[i + 1]].tolist() or None
        from_intrabar = path is not None
        if path is None:
            path = [o, h, l, c] if (h - o) <= (o - l) else [o, l, h, c]

        survivors: List[_Lot] = []
        exits: List[Tuple[_Lot, float, str, bool]] = []
        self._bar = i  # for exit levels that wait for ATR to warm up
        for lot in self.lots:
            # A lot filled on this bar's close has not lived through the bar yet.
            if self.s.process_orders_on_close and lot.entry_bar == i:
                survivors.append(lot)
                continue
            hit = self._walk_path(lot, path, sl, tp, tr)
            if hit is None:
                lot.high_water = max(lot.high_water, h)
                lot.low_water = min(lot.low_water, l)
                survivors.append(lot)
            else:
                exits.append((lot, *hit))

        if not exits:
            return
        for lot, price, reason, market in exits:
            self.lots = [lot] + [x for x in self.lots if x is not lot]
            self._exit_tag = self._fill_tag(lot, i, price, path, from_intrabar, sl, tp)
            self._close_lots(i, 1, price, reason, market)
            self._exit_tag = "order"
        self.lock = self.held_target

    def _fill_tag(self, lot: _Lot, i: int, price: float, path, from_intrabar: bool, sl: float, tp: float) -> str:
        """How the exit price was found. gap: the bar opened through the level (no path assumption needed);
        intrabar: the order came from the finer price path; ohlc_clear: only one level was inside the bar's range;
        ohlc_ambiguous: both the stop and the target were inside the range, so the open -> nearer extreme -> farther
        extreme guess decided which filled. For those the P&L of the other outcome is kept as a bound."""
        if price == path[0]:
            tag = "gap"
        elif from_intrabar:
            tag = "intrabar"
        else:
            stop, target = self._levels(lot, sl, tp)
            h, l = self.h[i], self.l[i]
            both = stop is not None and target is not None and l <= min(stop, target) and max(stop, target) <= h
            tag = "ohlc_ambiguous" if both else "ohlc_clear"
            if both:
                other = stop if abs(price - target) < abs(price - stop) else target
                delta = lot.side * lot.qty * (other - price) * self.s.point_value
                self.ambiguous_delta[0] += min(delta, 0.0)
                self.ambiguous_delta[1] += max(delta, 0.0)
        self.fill_tags[tag] += 1
        return tag

    def _levels(self, lot: _Lot, sl: float, tp: float) -> Tuple[Optional[float], Optional[float]]:
        """(fixed stop, target) on the tick grid for a lot; they depend only on the lot, so computed once."""
        if lot.levels is None:
            e, side = lot.entry_price, lot.side
            tick = self.s.tick_size
            on_tick = (lambda x: round(round(x / tick) * tick, 10)) if tick > 0 else (lambda x: x)
            if self.exits:  # exits() in the strategy code: separate long / short values, basis set in exits()
                basis = self.exits.get("basis", "points")
                stop_v = self.exits["long_stop" if side > 0 else "short_stop"]
                target_v = self.exits["long_target" if side > 0 else "short_target"]
                use_stop, use_target = bool(stop_v), bool(target_v)
            else:  # Properties: the *_pct fields hold points when the basis is points
                basis, stop_v, target_v = self.s.stop_basis, self.s.stop_loss_pct, self.s.take_profit_pct
                use_stop, use_target = bool(sl), bool(tp)
            if basis == "points":
                fixed = on_tick(e - side * stop_v) if use_stop else None
                target = on_tick(e + side * target_v) if use_target else None
            elif basis == "atr":
                # ATR of the last bar completed before the order: an order at a bar's close knows that bar; an
                # order at the next open, or an explicit fill (it may be at the open), only knows the bar before
                k = lot.entry_bar if (self.s.process_orders_on_close and not self.fills_mode) else lot.entry_bar - 1
                atr = self.atr[k] if k >= 0 else float("nan")
                late = getattr(self, "_bar", -1) - 1
                if not np.isfinite(atr) and late > k and np.isfinite(self.atr[late]):
                    atr = self.atr[late]  # entered during warm-up: the first ATR of a completed bar sets the level
                if not np.isfinite(atr):  # still warming up: no level yet, ask again next bar (not cached)
                    return None, None
                fixed = on_tick(e - side * stop_v * atr) if use_stop else None
                target = on_tick(e + side * target_v * atr) if use_target else None
            elif basis == "capital":
                # price distance whose gross P&L on this lot equals pct x initial capital (fees not included)
                per_point = lot.qty * self.s.point_value
                fixed = on_tick(e - side * (stop_v / 100.0) * self.s.initial_capital / per_point) if use_stop else None
                target = on_tick(e + side * (target_v / 100.0) * self.s.initial_capital / per_point) if use_target else None
            else:  # price: % of the entry price
                fixed = on_tick(e * (1 - side * (stop_v / 100.0))) if use_stop else None
                target = on_tick(e * (1 + side * (target_v / 100.0))) if use_target else None
            lot.levels = (fixed, target)
        return lot.levels

    def _walk_path(self, lot: _Lot, path: List[float], sl: float, tp: float,
                   tr: float) -> Optional[Tuple[float, str, bool]]:
        """Return (fill price, reason, is_market_order) for the first level touched."""
        side = lot.side
        tick = self.s.tick_size
        on_tick = (lambda x: round(round(x / tick) * tick, 10)) if tick > 0 else (lambda x: x)  # exchange price grid
        fixed, target = self._levels(lot, sl, tp)
        trail = None
        trail_water = None  # the trailing level is recomputed only when the water mark has moved
        for k, b in enumerate(path):
            a = path[k - 1] if k else b
            if tr:
                water = lot.high_water if side > 0 else lot.low_water
                if water != trail_water:
                    trail, trail_water = on_tick(water * (1 - side * tr)), water
            # same choice as max/min over [fixed, trail] (ties keep fixed)
            if fixed is None:
                stop = trail
            elif trail is None:
                stop = fixed
            else:
                stop = max(fixed, trail) if side > 0 else min(fixed, trail)
            if stop is not None:
                if side * (b - stop) <= 0:
                    fill = min(a, stop) if side > 0 else max(a, stop)  # gap through the stop fills at a
                    lot.high_water, lot.low_water = max(lot.high_water, fill), min(lot.low_water, fill)
                    return fill, ("Trail" if trail is not None and stop == trail and stop != fixed else "SL"), True
            if target is not None and side * (b - target) >= 0:
                fill = max(a, target) if side > 0 else min(a, target)
                lot.high_water, lot.low_water = max(lot.high_water, fill), min(lot.low_water, fill)
                return fill, "TP", False
            lot.high_water = max(lot.high_water, b)
            lot.low_water = min(lot.low_water, b)
        return None
