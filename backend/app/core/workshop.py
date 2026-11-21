"""Strategy workshop: build a strategy from blocks the way a systematic desk does, and gate it.

Process (each step leaves a record):
  1. Hypothesis   mechanism + prediction + what would falsify it, timestamped before the first run.
  2. Design       signal blocks (bar data = Level 1 candles, so the result runs on any feed) + combine rule,
                  sizing (vol target with the MOP EWMA estimator, or fixed contracts), rebalance, costs.
  3. In-sample    the period before `is_end` only.
  4. Robustness   optional grid over one parameter: every point is a trial; PBO (CSCV) across the grid and the
                  stability of the neighbourhood.
  5. Multiple     every distinct design ever run under this strategy name is counted (ledger); DSR deflates the
     testing    best Sharpe by that count and the variance of the trials' Sharpes.
  6. Out-of-sample  after `is_end`; how many times it was looked at is recorded and shown.
  7. Costs        Sharpe at 2x costs must stay positive.
  8. Export       the exact generate_signals() source that was tested, for the Test app.
The engine executes the generated source itself, so the exported code is the tested code.
"""
import hashlib
import json
import math
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app.core.metrics import deflated_sharpe, pbo_cscv

DELTA = 60.0 / 61.0
LEDGER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../data/workshop"))

# name -> (label, params with defaults and bounds, source lines computing `s` in [-1, 1] from df)
BLOCKS: Dict[str, Dict[str, Any]] = {
    "tsmom": {"label": "Time-series momentum (MOP 2012)", "level": "L1 nến",
              "params": {"lookback": (252, 5, 1000)},
              "src": "s = np.sign(close - close.shift({lookback}))"},
    "ma_cross": {"label": "Giao cắt trung bình động", "level": "L1 nến",
                 "params": {"fast": (50, 2, 400), "slow": (200, 5, 1000)},
                 "src": "s = np.sign(close.rolling({fast}).mean() - close.rolling({slow}).mean())"},
    "breakout": {"label": "Breakout kênh Donchian (Turtle)", "level": "L1 nến",
                 "params": {"n": (55, 5, 500)},
                 "src": ("hi = df['high'].rolling({n}).max().shift(1); lo = df['low'].rolling({n}).min().shift(1)\n"
                         "    st = pd.Series(np.nan, index=df.index); st[close > hi] = 1.0; st[close < lo] = -1.0\n"
                         "    s = st.ffill().fillna(0.0)")},
    "meanrev_z": {"label": "Đảo chiều theo z-score", "level": "L1 nến",
                  "params": {"n": (20, 3, 500), "z_full": (2.0, 0.5, 5.0)},
                  "src": ("z = (close - close.rolling({n}).mean()) / close.rolling({n}).std()\n"
                          "    s = -(z / {z_full}).clip(-1, 1)")},
    "vol_scaled_trend": {"label": "Trend chuẩn hóa theo vol (Baltas-Kosowski)", "level": "L1 nến",
                         "params": {"lookback": (252, 5, 1000), "t_full": (2.0, 0.5, 5.0)},
                         "src": ("r = close.diff()\n"
                                 "    t = (close - close.shift({lookback})) / (r.rolling({lookback}).std() * np.sqrt({lookback}))\n"
                                 "    s = (t / {t_full}).clip(-1, 1)")},
    "bar_flow": {"label": "Dòng lệnh từ nến (BVC, Easley et al. 2012)", "level": "L1 nến (proxy của L3)",
                 "params": {"n": (20, 2, 500)},
                 "src": ("from scipy.stats import norm as _N\n"
                         "    dc = close.diff(); sd = dc.rolling(100).std().shift(1)\n"
                         "    f = (df['volume'] * (2 * _N.cdf(dc / sd) - 1)).rolling({n}).sum()\n"
                         "    s = np.sign(f)")},
    "ewmac": {"label": "EWMA crossover chuẩn hóa vol (Carver 2015)", "level": "L1 nến",
              "params": {"fast": (16, 2, 200), "slow": (64, 4, 800)},
              "src": ("sd = close.diff().ewm(span=25).std()\n"
                      "    raw = (close.ewm(span={fast}).mean() - close.ewm(span={slow}).mean()) / sd\n"
                      "    s = (raw / raw.abs().expanding(250).mean() / 2).clip(-1, 1)")},
    "high52": {"label": "Vị trí trong kênh n phiên (George-Hwang 2004)", "level": "L1 nến",
               "params": {"n": (252, 20, 1000)},
               "src": ("hi = df['high'].rolling({n}).max(); lo = df['low'].rolling({n}).min()\n"
                       "    s = (2 * (close - lo) / (hi - lo).replace(0, np.nan) - 1).clip(-1, 1)")},
    "rsi_rev": {"label": "RSI đảo chiều (Wilder 1978)", "level": "L1 nến",
                "params": {"n": (14, 2, 100), "band": (20.0, 5.0, 50.0)},
                "src": ("d = close.diff()\n"
                        "    up = d.clip(lower=0).ewm(alpha=1 / {n}, adjust=False).mean()\n"
                        "    dn = (-d).clip(lower=0).ewm(alpha=1 / {n}, adjust=False).mean()\n"
                        "    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))\n"
                        "    s = (-(rsi - 50) / {band}).clip(-1, 1)")},
    "vol_managed": {"label": "Long theo vol thấp (Moreira-Muir 2017)", "level": "L1 nến",
                    "params": {"n": (20, 5, 250)},
                    "src": ("rv = close.diff().rolling({n}).std()\n"
                            "    s = (rv.expanding(250).median() / rv).clip(0, 1)")},
    "clv_flow": {"label": "Dòng lệnh vị trí đóng cửa (CLV × volume)", "level": "L1 nến (proxy của L3)",
                 "params": {"n": (20, 2, 500)},
                 "src": ("rng = (df['high'] - df['low']).replace(0, np.nan)\n"
                         "    clv = ((close - df['low']) - (df['high'] - close)) / rng\n"
                         "    s = np.sign((clv * df['volume']).rolling({n}).sum())")},
}


# Regime filters: a 0/1 gate applied to the combined signal; every input is known at bar t (causal).
FILTERS: Dict[str, Dict[str, str]] = {
    "none": {"label": "Không lọc", "src": ""},
    "vol_low": {"label": "Chỉ khi vol thấp (≤ trung vị lũy kế)",
                "src": "rv = close.diff().rolling(20).std()\n    f = (rv <= rv.expanding(250).median()).astype(float)\n    out = out * f"},
    "vol_high": {"label": "Chỉ khi vol cao (> trung vị lũy kế)",
                 "src": "rv = close.diff().rolling(20).std()\n    f = (rv > rv.expanding(250).median()).astype(float)\n    out = out * f"},
    "trend_align": {"label": "Chỉ theo hướng MA200",
                    "src": "tr = np.sign(close - close.rolling(200).mean())\n    out = out.where(np.sign(out) == tr, 0.0)"},
}


def _num(v, lo, hi, name):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(x) or x < lo or x > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return x


def build_source(signals: List[Dict[str, Any]], combine: str = "mean", filter: str = "none") -> str:
    """Python source of generate_signals(df) for the Test app. Only whitelisted blocks with numeric parameters
    reach the source, so it is safe to execute."""
    if not signals:
        raise ValueError("add at least one signal block")
    parts, sig = [], []
    for i, b in enumerate(signals):
        spec = BLOCKS.get(b.get("block"))
        if not spec:
            raise ValueError(f"unknown block {b.get('block')}")
        p = {}
        for k, (dflt, lo, hi) in spec["params"].items():
            x = _num(b.get("params", {}).get(k, dflt), lo, hi, f"{b['block']}.{k}")
            p[k] = int(x) if isinstance(dflt, int) else x
            sig.append(f"{b['block']}{i}_{k}={p[k]!r}")
        w = _num(b.get("weight", 1.0), 0, 10, "weight")
        src = spec["src"].format(**{k: f"{b['block']}{i}_{k}" for k in p})
        parts.append(f"    # {spec['label']}\n    {src}\n    S.append(({w!r}, pd.Series(s, index=df.index).fillna(0.0)))")
    comb = ("    tot = sum(w for w, _ in S) or 1.0\n    out = sum(w * x for w, x in S) / tot"
            if combine == "mean" else
            "    out = np.sign(sum(np.sign(x) * w for w, x in S))")
    if filter not in FILTERS:
        raise ValueError(f"unknown filter {filter}")
    if FILTERS[filter]["src"]:
        comb += f"\n    # {FILTERS[filter]['label']}\n    " + FILTERS[filter]["src"] + "\n    out = out.fillna(0.0)"
    return ("import numpy as np\nimport pandas as pd\n\n"
            f"def generate_signals(df: pd.DataFrame, {', '.join(sig)}) -> np.ndarray:\n"
            "    \"\"\"Generated by the Development Lab workshop. Causal: s at bar t uses bars <= t.\n"
            "    Value in [-1, 1]: sign = direction, size = conviction.\"\"\"\n"
            "    close = df['close']\n    S = []\n" + "\n".join(parts) + "\n" + comb +
            "\n    return out.clip(-1, 1).to_numpy()\n")


def run_source(src: str, df: pd.DataFrame) -> np.ndarray:
    ns: Dict[str, Any] = {}
    exec(compile(src, "<workshop>", "exec"), ns)            # source built only from whitelisted blocks
    return np.asarray(ns["generate_signals"](df), float)


# ---------- backtest ----------
def _bars_per_year(idx: pd.DatetimeIndex) -> float:
    yrs = (idx[-1] - idx[0]).days / 365.25
    return len(idx) / yrs if yrs > 0 else 252.0


# Position sizing, written once as source: the Dev backtest executes it, and the code exported to the Test app embeds
# the very same text, so both apps hold the same contracts on the same bars.
POSITION_SRC = """
def _positions(df, s, method="vol_target", target=0.10, contracts=1.0, rebalance="monthly", capital=1_000_000.0,
               point_value=50.0, n_instruments=1, step=0.1, vol_est="ewma"):
    \"\"\"Contracts held from the close of each bar. s in [-1, 1] = direction x conviction.
    vol_target: target x capital / sqrt(n_instruments) / (annualized EWMA vol of price changes x point value),
    EWMA centre of mass 60 bars (Moskowitz-Ooi-Pedersen 2012). Decided only on rebalance bars (last bar of the
    month/week, or every bar), rounded to `step` contracts, carried forward in between.
    vol_est="gk": the same EWMA applied to the Garman-Klass (1980) range variance per bar, in points:
    0.5 (H - L)^2 - (2 ln 2 - 1) (C - O)^2.\"\"\"
    idx = pd.DatetimeIndex(df["dt"]) if "dt" in df.columns else pd.DatetimeIndex(df.index)
    close = pd.Series(df["close"].to_numpy(dtype=float), index=idx)
    s = pd.Series(np.asarray(s, dtype=float), index=idx).clip(-1, 1).fillna(0.0)
    dp = close.diff()
    yrs = (idx[-1] - idx[0]).days / 365.25
    bpy = len(idx) / yrs if yrs > 0 else 252.0
    if rebalance == "bar":
        decide = pd.Series(True, index=idx)
    else:
        t = idx.to_series()
        decide = t.groupby(idx.to_period({"monthly": "M", "weekly": "W"}[rebalance])).transform("max") == t
    if method == "fixed":
        size = pd.Series(float(contracts), index=idx)
    else:
        a = 1.0 - 60.0 / 61.0
        if vol_est == "gk":
            o, h, l = (pd.Series(df[k].to_numpy(dtype=float), index=idx) for k in ("open", "high", "low"))
            var = (0.5 * (h - l) ** 2 - (2 * math.log(2) - 1) * (close - o) ** 2).ewm(alpha=a, adjust=True).mean()
        else:
            var = (dp ** 2).ewm(alpha=a, adjust=True).mean() - dp.ewm(alpha=a, adjust=True).mean() ** 2
        size = target * capital / math.sqrt(n_instruments) / (np.sqrt(var.clip(lower=0) * bpy) * point_value)
    tgt = (s * size).where(decide & size.notna() & np.isfinite(size))
    k = round(1.0 / step)
    return (tgt * k).round().div(k).ffill().fillna(0.0)
"""
_POS_NS: Dict[str, Any] = {"np": np, "pd": pd, "math": math}
exec(compile(POSITION_SRC, "<positions>", "exec"), _POS_NS)
positions = _POS_NS["_positions"]


def backtest(frames: Dict[str, pd.DataFrame], insts: Dict[str, Dict[str, Any]], src: str, sizing: Dict[str, Any],
             rebalance: str, costs: Dict[str, float], capital: float, runner=None, step: float = 0.1) -> Dict[str, Any]:
    """frames: symbol -> bars indexed by time (back-adjusted continuous). Returns daily-aggregated net PnL.
    Fill model: contracts decided at the close of bar t are held over bar t+1 (close-to-close P&L); each contract
    traded costs commission + slippage ticks x tick x point value (per side)."""
    n_sym = len(frames)
    pnl_all = []
    for sym, df in frames.items():
        pv, tick = insts[sym]["point_value"], insts[sym]["tick"]
        sig = (runner or run_source)(src, df)
        contracts = positions(df, sig, sizing.get("method", "vol_target"), float(sizing.get("target", 0.10)),
                              float(sizing.get("contracts", 1)), rebalance, capital, pv, n_sym, step,
                              sizing.get("vol_est", "ewma"))
        contracts.index = df.index
        dp = df["close"].diff()
        held = contracts.shift(1).fillna(0.0)
        traded = contracts.diff().abs().fillna(contracts.abs())
        cost = traded * (costs.get("commission", 2.5) + costs.get("slippage_ticks", 1.0) * tick * pv)
        gross = held * dp.fillna(0.0) * pv
        day = df.index.normalize()
        pnl_all.append(pd.DataFrame({"gross": gross.groupby(day).sum(), "cost": cost.groupby(day).sum(),
                                     "turn": traded.groupby(day).sum()}))
    P = sum(pnl_all) if len(pnl_all) == 1 else pd.concat(pnl_all).groupby(level=0).sum()
    return P


def export_for_test(src: str, sizing: Dict[str, Any], rebalance: str, capital: float, point_value: float,
                    n_instruments: int) -> str:
    """Code for the Test app: the tested signal + the same position rule, returning WHOLE contracts (the Test engine
    takes whole numbers of entries). Test settings that reproduce the Dev backtest: order size fixed 1 contract,
    pyramiding >= the largest position, direction long & short, fill on bar close, commission per contract,
    slippage in ticks."""
    body = src.replace("def generate_signals(", "def _signal(", 1)
    m = sizing.get("method", "vol_target")
    return (body + "\nimport math\n" + POSITION_SRC +
            f"\n\ndef generate_signals(df, capital={float(capital)!r}, point_value={float(point_value)!r}, "
            f"target_vol={float(sizing.get('target', 0.10))!r}, n_instruments={int(n_instruments)}):\n"
            f"    \"\"\"Exported from the Development Lab. Whole contracts held from each bar's close.\n"
            f"    Test settings: fixed 1 contract per entry, pyramiding >= max |position|, long & short, fill on close,\n"
            f"    commission per contract, slippage in ticks.\"\"\"\n"
            f"    s = _signal(df.set_index('dt') if 'dt' in df.columns else df)\n"
            f"    return _positions(df, s, {m!r}, target_vol, {float(sizing.get('contracts', 1))!r}, {rebalance!r}, capital,\n"
            f"                      point_value, n_instruments, step=1.0, vol_est={sizing.get('vol_est', 'ewma')!r}).to_numpy()\n")


def stats(net: pd.Series, capital: float) -> Dict[str, Any]:
    x = (net / capital).to_numpy()
    if len(x) < 30 or x.std() == 0:
        return {"days": int(len(x)), "sharpe": None}
    sr = x.mean() / x.std(ddof=1); z = (x - x.mean()) / x.std()
    g3, g4 = float(np.mean(z ** 3)), float(np.mean(z ** 4))
    eq = np.cumsum(x)
    return {"days": int(len(x)), "sharpe": float(sr * math.sqrt(252)), "sr_daily": float(sr),
            "psr0": float(deflated_sharpe(sr, [], len(x), g3, g4, sr0=0.0)), "skew": g3, "kurt": g4,
            "ann_ret": float(x.mean() * 252), "ann_vol": float(x.std(ddof=1) * math.sqrt(252)),
            "max_dd": float((eq - np.maximum.accumulate(eq)).min())}


# ---------- ledger ----------
def _slug(name: str) -> str:
    s = "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-")
    return s[:60] or "strategy"


def ledger_load(name: str) -> Dict[str, Any]:
    p = os.path.join(LEDGER_DIR, _slug(name) + ".json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return {"name": name, "created": time.time(), "hypothesis": None, "trials": {}, "oos_views": 0}


def ledger_save(led: Dict[str, Any]):
    os.makedirs(LEDGER_DIR, exist_ok=True)
    with open(os.path.join(LEDGER_DIR, _slug(led["name"]) + ".json"), "w", encoding="utf-8") as fh:
        json.dump(led, fh, ensure_ascii=False, indent=1)


def design_hash(spec: Dict[str, Any], src: str) -> str:
    key = json.dumps({"src": src, "sizing": spec.get("sizing"), "rebalance": spec.get("rebalance"),
                      "symbols": sorted(spec.get("symbols", [])), "tf": spec.get("timeframe")}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


# ---------- the pipeline ----------
def g3_gate(grid_out) -> Dict[str, Any]:
    """Parameter robustness = a plateau: every grid point profitable and median >= half of the best.
    PBO (Bailey et al.) is reported alongside: high PBO with a flat plateau means "picking the best point is a
    coin flip", so use a central value, not that the strategy is overfit."""
    name = "Độ bền tham số: cả vùng dương, trung vị ≥ 50% đỉnh"
    if not grid_out:
        return {"id": "G3", "name": name, "pass": None, "detail": "thêm lưới tham số để kiểm"}
    srs = [r["sharpe"] for r in grid_out["rows"] if r["sharpe"] is not None]
    if len(srs) < 2 or grid_out.get("stability") is None:
        return {"id": "G3", "name": name, "pass": False, "detail": "lưới quá ngắn hoặc không có Sharpe dương"}
    ok = min(srs) > 0 and grid_out["stability"] >= 0.5
    pbo = grid_out.get("pbo") or {}
    advice = (" → chọn tham số ‘tốt nhất’ không đáng tin, dùng giá trị giữa vùng" if pbo.get("pbo", 0) >= 0.2 and ok else "")
    return {"id": "G3", "name": name, "pass": bool(ok),
            "detail": f"Sharpe {min(srs):.2f}…{max(srs):.2f}, ổn định {grid_out['stability']:.2f}, PBO {pbo.get('pbo', float('nan')) * 100:.0f}%{advice}"}


def evaluate(spec: Dict[str, Any], frames: Dict[str, pd.DataFrame], insts: Dict[str, Dict[str, Any]],
             persist: bool = True, source: Optional[str] = None, runner=None) -> Dict[str, Any]:
    """source/runner: evaluate a given generate_signals() source (e.g. coded from a paper) instead of blocks; the
    runner executes it (the paper lab passes a sandboxed one). Grids over blocks are skipped in that mode."""
    capital = float(spec.get("capital", 1_000_000))
    is_end = pd.Timestamp(spec["is_end"])
    show_oos = bool(spec.get("show_oos"))
    costs = spec.get("costs", {"commission": 2.5, "slippage_ticks": 1.0})
    led = ledger_load(spec["name"])
    hyp = spec.get("hypothesis") or {}
    if led["hypothesis"] is None and all((hyp.get(k) or "").strip() for k in ("mechanism", "prediction", "falsifier")):
        led["hypothesis"] = {**hyp, "registered_at": time.time()}

    def run(signals):
        src = source if source is not None else build_source(signals, spec.get("combine", "mean"), spec.get("filter", "none"))
        P = backtest(frames, insts, src, spec.get("sizing", {}), spec.get("rebalance", "monthly"), costs, capital, runner)
        return src, P

    src, P = run(spec.get("signals") or [])
    net = P["gross"] - P["cost"]
    is_net, oos_net = net[net.index <= is_end], net[net.index > is_end]
    h = design_hash(spec, src)
    st_is = stats(is_net, capital)
    led["trials"][h] = {"t": time.time(), "sr_daily": st_is.get("sr_daily"), "signals": spec.get("signals") or "source"}

    # robustness grid (each point is a trial)
    grid_out = None
    g = spec.get("grid")
    if g and g.get("values") and source is None:
        bi, key = int(g["block_index"]), g["param"]
        cols, rows = {}, []
        for v in g["values"][:25]:
            sigs = json.loads(json.dumps(spec["signals"]))
            sigs[bi].setdefault("params", {})[key] = v
            s2, P2 = run(sigs)
            n2 = (P2["gross"] - P2["cost"]); n2 = n2[n2.index <= is_end]
            st2 = stats(n2, capital); cols[str(v)] = n2
            rows.append({"value": v, "sharpe": st2.get("sharpe")})
            led["trials"][design_hash(spec, s2)] = {"t": time.time(), "sr_daily": st2.get("sr_daily"), "signals": sigs}
        M = pd.DataFrame(cols).fillna(0.0)
        pbo = pbo_cscv(M.to_numpy() / capital, s=16) if M.shape[1] >= 2 else None
        srs = [r["sharpe"] for r in rows if r["sharpe"] is not None]
        grid_out = {"param": f"{spec['signals'][bi]['block']}.{key}", "rows": rows, "pbo": pbo,
                    "stability": (float(np.median(srs)) / max(srs)) if srs and max(srs) > 0 else None}

    # multiple testing over every design in the ledger
    trial_srs = [t["sr_daily"] for t in led["trials"].values() if t.get("sr_daily") is not None]
    n_trials = len(trial_srs)
    dsr = None
    if st_is.get("sharpe") is not None:
        dsr = (deflated_sharpe(st_is["sr_daily"], trial_srs, st_is["days"], st_is["skew"], st_is["kurt"])
               if n_trials >= 2 else st_is["psr0"])

    # costs x2
    net2 = (P["gross"] - 2 * P["cost"]); st_c2 = stats(net2[net2.index <= is_end], capital)

    st_oos = None
    if show_oos:
        led["oos_views"] = led.get("oos_views", 0) + 1
        st_oos = stats(oos_net, capital)

    gates = [
        {"id": "G1", "name": "Giả thuyết đăng ký trước", "pass": led["hypothesis"] is not None,
         "detail": "cơ chế + dự đoán + điều kiện bác bỏ, có dấu thời gian" if led["hypothesis"] else "điền đủ 3 ô giả thuyết"},
        {"id": "G2", "name": "Trong mẫu: PSR(0) ≥ 95%", "pass": (st_is.get("psr0") or 0) >= 0.95,
         "detail": f"PSR = {st_is.get('psr0', 0) * 100:.1f}%" if st_is.get("psr0") is not None else "chưa đủ dữ liệu"},
        g3_gate(grid_out),
        {"id": "G4", "name": f"Đa kiểm định: DSR ≥ 95% (N = {n_trials} thiết kế)", "pass": (dsr or 0) >= 0.95,
         "detail": f"DSR = {dsr * 100:.1f}%" if dsr is not None else "chưa đủ dữ liệu"},
        {"id": "G5", "name": "Chịu phí ×2: Sharpe > 0", "pass": (st_c2.get("sharpe") or -1) > 0,
         "detail": f"Sharpe ở phí ×2 = {st_c2['sharpe']:.2f}" if st_c2.get("sharpe") is not None else "chưa đủ dữ liệu"},
        {"id": "G6", "name": "Ngoài mẫu: Sharpe > 0 và ≥ 50% trong mẫu", "pass": None if st_oos is None else
         bool(st_oos.get("sharpe") is not None and st_is.get("sharpe") and st_oos["sharpe"] > 0 and st_oos["sharpe"] >= 0.5 * st_is["sharpe"]),
         "detail": "chưa mở dữ liệu ngoài mẫu (chỉ mở khi thiết kế đã chốt)" if st_oos is None else
         f"Sharpe ngoài mẫu = {st_oos.get('sharpe') or 0:.2f}; đã xem {led['oos_views']} lần" + (" ⚠ xem nhiều lần = ngoài mẫu bị ‘dùng’" if led["oos_views"] > 1 else "")},
    ]
    if persist:
        ledger_save(led)
    step = max(1, len(net) // 600)
    eq = (net.cumsum() / capital)
    sym0 = sorted(frames)[0]
    export = export_for_test(src, spec.get("sizing", {}), spec.get("rebalance", "monthly"), capital,
                             insts[sym0]["point_value"], len(frames))
    return {"source": src, "export": export, "export_symbol": sym0, "design": h, "is": st_is, "oos": st_oos, "cost2": st_c2, "grid": grid_out, "dsr": dsr,
            "n_trials": n_trials, "gates": gates, "hypothesis": led["hypothesis"], "oos_views": led.get("oos_views", 0),
            "is_end": str(is_end.date()), "equity": {"dates": [str(d.date()) for d in eq.index[::step]],
                                                      "values": [float(v) for v in eq.iloc[::step]]},
            "cost_per_year": float(P["cost"].sum() / max(1e-9, len(P) / 252)),
            "turnover_per_year": float(P["turn"].sum() / max(1e-9, len(P) / 252))}
