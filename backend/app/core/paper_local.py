"""Local paper reader: no AI call, no tokens. Rules over the extracted PDF text find what a quant needs to start:
the idea families the paper is about (with the sentences that say so), lookback windows, reported statistics,
sample period, assets, formula lines, and ideas this lab has no block for yet. The output seeds Discovery, which
then develops variants around the idea instead of copying the paper.

Limits (stated in the UI): keyword rules miss ideas phrased unusually and cannot follow an argument; formulas
come out as the PDF text layer gives them. Claude reading stays available as an optional deeper pass."""
import re
from collections import Counter
from typing import Any, Dict, List

# family -> (keywords with weights, blocks that implement it)
FAMILIES = {
    "trend": ({"time-series momentum": 3, "time series momentum": 3, "trend following": 3, "trend-following": 3,
               "momentum": 1, "moving average": 2, "breakout": 2, "donchian": 3, "trend": 1, "intraday momentum": 2},
              ["tsmom", "vol_scaled_trend", "ewmac", "ma_cross", "breakout", "high52"]),
    "reversal": ({"reversal": 2, "mean reversion": 3, "mean-reversion": 3, "contrarian": 2, "overreaction": 2,
                  "reverts": 1, "liquidity provision": 2, "rsi": 2}, ["meanrev_z", "rsi_rev"]),
    "flow": ({"order flow": 3, "order imbalance": 3, "imbalance": 1, "signed volume": 2, "volume": 0.5,
              "hedging demand": 2, "gamma": 1, "flows": 1}, ["bar_flow", "clv_flow"]),
    "volatility": ({"volatility scaling": 3, "volatility-scaled": 3, "volatility targeting": 3, "risk parity": 2,
                    "realized volatility": 1, "ex ante volatility": 2, "volatility-managed": 3}, ["vol_managed"]),
}
UNSUPPORTED = {"carry": "carry / roll yield (cần giá các kỳ hạn)", "term structure": "cấu trúc kỳ hạn",
               "cross-sectional": "xếp hạng chéo nhiều tài sản (cần rổ lớn)", "option": "dữ liệu quyền chọn",
               "seasonal": "tính mùa vụ", "earnings": "dữ liệu doanh nghiệp", "sentiment": "dữ liệu tâm lý/tin tức",
               "value": "định giá (value)"}
ASSETS = {"equity": "cổ phiếu/chỉ số", "s&p": "S&P", "bond": "trái phiếu", "treasury": "trái phiếu",
          "commodit": "hàng hóa", "currenc": "tiền tệ", "fx": "tiền tệ", "gold": "vàng", "crude": "dầu"}
UNIT = {"day": 1, "trading day": 1, "week": 5, "month": 21, "year": 252}
LOOKBACK = re.compile(r"\b(\d{1,3})[\s-]*(trading day|day|week|month|year)s?\b", re.I)
SHARPE = re.compile(r"sharpe ratios?\D{0,60}?(-?\d\.\d{1,3})", re.I)
TSTAT = re.compile(r"t-stat(?:istic)?s?\D{0,25}?(-?\d{1,2}\.\d{1,3})", re.I)
PERIOD = re.compile(r"\b((?:19|20)\d\d)\s*(?:-|–|to|through|and)\s*((?:19|20)\d\d)\b")
MATHY = re.compile(r"[=∑Σσµμβλθ×√≤≥]")
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f]")
GARBLE = re.compile(r"\d[a-z]\d{2,}")


def _pages(text: str) -> List[tuple]:
    parts = re.split(r"\n\[page (\d+)\]\n", text)
    return [(int(parts[i]), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def _sentence(s: str, i: int, j: int) -> str:
    a = max(s.rfind(".", 0, i), s.rfind("\n\n", 0, i)) + 1
    b = s.find(".", j)
    return re.sub(r"\s+", " ", s[a:(b + 1 if b > 0 else j + 120)]).strip()[:220]


def _refs_start(pages):
    for p, t in pages:
        if p > min(3, len(pages) // 2) and re.search(r"^\s*(References|Bibliography)\s*$", t, re.M | re.I):
            return p
    return 10 ** 6


def read(text: str) -> Dict[str, Any]:
    pages = _pages(text) or [(1, text)]
    stop = _refs_start(pages)
    body = [(p, t) for p, t in pages if p < stop]
    low = [(p, t, t.lower()) for p, t in body]
    fam = []
    for name, (kw, blocks) in FAMILIES.items():
        score, ev = 0.0, []
        for k, w in kw.items():
            for p, t, l in low:
                for m in re.finditer(re.escape(k), l):
                    score += w
                    if len(ev) < 4 and w >= 2:
                        ev.append({"page": p, "quote": _sentence(t, m.start(), m.end())})
        if score > 0:
            fam.append({"family": name, "score": round(score, 1), "blocks": blocks, "evidence": ev})
    fam.sort(key=lambda f: -f["score"])
    total = sum(f["score"] for f in fam) or 1
    for f in fam:
        f["share"] = round(f["score"] / total, 3)

    lbs = Counter()
    lb_ev = {}
    for p, t, _ in low:
        for m in LOOKBACK.finditer(t):
            n, u = int(m.group(1)), m.group(2).lower()
            bars = n * UNIT[u]
            if 2 <= bars <= 1000 and not (u == "year" and n > 20):
                lbs[bars] += 1
                lb_ev.setdefault(bars, {"page": p, "quote": _sentence(t, m.start(), m.end()), "text": m.group(0)})
    lookbacks = [{"bars": b, "count": c, **lb_ev[b]} for b, c in lbs.most_common(6)]

    metrics = []
    for kind, rx in (("Sharpe", SHARPE), ("t-stat", TSTAT)):
        for p, t, _ in low:
            for m in rx.finditer(t):
                if len([x for x in metrics if x["kind"] == kind]) < 8:
                    metrics.append({"kind": kind, "value": float(m.group(1)), "page": p, "quote": _sentence(t, m.start(), m.end())})
    periods = Counter()
    for _, t, _ in low[:6]:
        for m in PERIOD.finditer(t):
            if m.group(1) < m.group(2):
                periods[f"{m.group(1)}–{m.group(2)}"] += 1
    formulas = []
    for p, t in body:
        for line in t.split("\n"):
            s = line.strip()
            if (6 <= len(s) <= 160 and MATHY.search(s) and "http" not in s and "\t\t" not in s
                    and not GARBLE.search(s) and sum(ch.isalpha() for ch in s) < 0.75 * len(s)):
                formulas.append({"page": p, "text": CTRL.sub("□", s), "glyphs_lost": bool(CTRL.search(s))})
    alltext = " ".join(l for _, _, l in low)
    assets = sorted({v for k, v in ASSETS.items() if k in alltext})
    unsupported = [{"key": k, "label": v, "count": alltext.count(k)} for k, v in UNSUPPORTED.items() if alltext.count(k) >= 3]
    intraday = sum(alltext.count(k) for k in ("intraday", "half-hour", "30 minutes", "minute")) >= 5

    # seeds: lookbacks from the paper mapped onto the blocks of its main families
    seeds = []
    main = [f for f in fam if f["blocks"]][:2]
    for f in main:
        for b in f["blocks"]:
            key = {"tsmom": "lookback", "vol_scaled_trend": "lookback", "breakout": "n", "meanrev_z": "n",
                   "bar_flow": "n", "ma_cross": None, "ewmac": None, "high52": "n", "rsi_rev": "n", "clv_flow": "n",
                   "vol_managed": "n"}[b]
            if key is None:
                continue
            for lb in lookbacks[:3]:
                lo, hi = (3, 60) if b in ("meanrev_z", "bar_flow", "rsi_rev", "clv_flow") else (5, 250) if b == "vol_managed" else (20, 1000)   # short windows for reversal/flow
                if lo <= lb["bars"] <= hi:
                    seeds.append({"block": b, "params": {key: lb["bars"]}, "why": f"“{lb['text']}” (tr. {lb['page']})"})
    first = [ln.strip() for ln in (pages[0][1].split("\n") if pages else []) if sum(c.isalpha() for c in ln) >= 10]
    title = re.sub(r"\s+", " ", first[0])[:140] if first else ""
    ab = re.search(r"Abstract\s*(.{80,1200}?)(?:\n\s*(?:JEL|Keywords|1\s+Introduction)|$)", text, re.S | re.I)
    garbled = len(GARBLE.findall(text)) / max(1, len(text.split()))
    return {"engine": "local (0 token)", "title": title, "text_quality": "lỗi font/mã hóa" if garbled > 0.01 else "tốt",
            "abstract": re.sub(r"\s+", " ", ab.group(1)).strip()[:1100] if ab else "",
            "families": fam, "lookbacks": lookbacks, "metrics": metrics,
            "period": periods.most_common(1)[0][0] if periods else None, "assets": assets,
            "formulas": formulas[:25], "unsupported": unsupported,
            "timeframe": "30m" if intraday else "1D", "intraday": intraday, "seeds": seeds[:12],
            "pages_read": len(body), "refs_from": stop if stop < 10 ** 6 else None}
