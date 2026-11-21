"""Backtest report as a PDF (Report button).

Shows results only: performance, risk, trade statistics, verdict, charts. It never receives or prints the strategy
code, its parameters, the code hash or run id, so a shared report does not reveal how the strategy works.
Drawn directly with PyMuPDF (vector text and charts, A4 portrait). A system TTF with Vietnamese glyphs is used
when available; otherwise diacritics are stripped so the text stays readable with the built-in Helvetica.
"""
from __future__ import annotations

import datetime as _dt
import math
import os
import unicodedata
from typing import Any, Dict, List, Optional, Sequence

import pymupdf

W, H = 595.0, 842.0           # A4 points
M = 40.0                      # page margin
INK = (0.055, 0.067, 0.086)
INK2 = (0.30, 0.33, 0.38)
INK3 = (0.50, 0.53, 0.58)
LINE = (0.88, 0.89, 0.91)
ACCENT = (0.184, 0.42, 1.0)
POS = (0.06, 0.54, 0.37)
NEG = (0.82, 0.23, 0.25)
WARN = (0.70, 0.42, 0.0)
SOFT = {"pos": (0.89, 0.96, 0.93), "warn": (1.0, 0.96, 0.88), "neg": (0.99, 0.90, 0.90)}
BG = (1.0, 1.0, 1.0)

def _hex(x):
    return tuple(int(x[i:i + 2], 16) / 255 for i in (0, 2, 4))


# Same palette as the app (style.css tokens): the report follows the theme on screen when exported
THEMES = {
    "light": dict(BG="ffffff", INK="0e1116", INK2="4b5260", INK3="6f7784", LINE="e4e6ea", ACCENT="2f6bff",
                  POS="0f8a5f", NEG="d23a3f", WARN="b26a00"),
    "dark": dict(BG="0d0f12", INK="e7e9ec", INK2="a0a6b0", INK3="7c838f", LINE="1c2027", ACCENT="3d77ff",
                 POS="34c38f", NEG="f2585d", WARN="e8a33d"),
}


def _theme(name):
    global BG, INK, INK2, INK3, LINE, ACCENT, POS, NEG, WARN, SOFT
    t = {k: _hex(v) for k, v in THEMES.get(name, THEMES["light"]).items()}
    BG, INK, INK2, INK3, LINE, ACCENT, POS, NEG, WARN = (t[k] for k in ("BG", "INK", "INK2", "INK3", "LINE", "ACCENT", "POS", "NEG", "WARN"))
    mix = lambda c: tuple(b + (x - b) * 0.14 for x, b in zip(c, BG))
    SOFT = {"pos": mix(POS), "warn": mix(WARN), "neg": mix(NEG)}

_FONT_CANDIDATES = [  # (regular, bold); first pair that exists wins
    (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
    (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]


def _fonts():
    for reg, bold in _FONT_CANDIDATES:
        if os.path.exists(reg) and os.path.exists(bold):
            return reg, bold
    return None, None


def _ascii(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).encode("latin-1", "replace").decode("latin-1")


def _pct(v, d=1, sign=False):
    if v is None:
        return "–"
    return f"{v:+.{d}f}%" if sign else f"{v:.{d}f}%"


def _num(v, d=2):
    return "–" if v is None else f"{v:,.{d}f}"


def _money(v):
    return "–" if v is None else f"{'-' if v < 0 else ''}${abs(v):,.0f}"


class _Doc:
    def __init__(self):
        self.doc = pymupdf.open()
        reg, bold = _fonts()
        self.vn = reg is not None
        self.f = {"r": pymupdf.Font(fontfile=reg) if reg else pymupdf.Font("helv"),
                  "b": pymupdf.Font(fontfile=bold) if bold else pymupdf.Font("hebo"),
                  "m": pymupdf.Font("cour")}
        self.files = {"r": reg, "b": bold}
        self.page = None
        self.y = M

    def new_page(self):
        self.page = self.doc.new_page(width=W, height=H)
        self.page.draw_rect(pymupdf.Rect(0, 0, W, 10), color=None, fill=INK)
        self.page.draw_rect(pymupdf.Rect(W - M - 10, 0, W - M, 10), color=None, fill=ACCENT)
        self.y = M
        return self.page

    BUILTIN = {"r": pymupdf.Font("helv"), "b": pymupdf.Font("hebo"), "m": pymupdf.Font("cour")}

    def _pick(self, s, font):
        """Latin-1 strings (numbers, dates, %, $) use the built-in Base-14 font: system TTFs share one glyph between
        "-" / U+2010 and " " / U+00A0, so copied numbers would come out with the wrong characters. Vietnamese text
        needs the TTF."""
        s = str(s)
        if font == "m" or all(ord(ch) < 256 for ch in s) or not self.vn:
            return (_ascii(s) if not all(ord(ch) < 256 for ch in s) else s), self.BUILTIN[font]
        return s, self.f[font]

    def _t(self, s, font):
        return self._pick(s, font)[0]

    def width(self, s, size, font="r"):
        t, f = self._pick(s, font)
        return f.text_length(t, fontsize=size)

    def text(self, x, y, s, size=9, font="r", color=None, align="left"):
        color = color or INK
        s, fo = self._pick(s, font)
        if align == "right":
            x -= fo.text_length(s, fontsize=size)
        elif align == "center":
            x -= fo.text_length(s, fontsize=size) / 2
        tw = pymupdf.TextWriter(self.page.rect)
        tw.append((x, y), s, font=fo, fontsize=size)
        tw.write_text(self.page, color=color)

    def wrap(self, x, y, s, width, size=9, font="r", color=None, lead=1.35):
        """Greedy word wrap; returns the y after the last line."""
        words, line = str(s).split(), ""
        for w in words:
            t = f"{line} {w}".strip()
            if self.width(t, size, font) > width and line:
                self.text(x, y, line, size, font, color)
                y += size * lead
                line = w
            else:
                line = t
        if line:
            self.text(x, y, line, size, font, color)
            y += size * lead
        return y

    def need(self, h):
        if self.y + h > H - M - 20:
            self.new_page()

    def rule(self, y=None, color=None, width=0.6, dashed=True):
        y = self.y if y is None else y
        self.page.draw_line((M, y), (W - M, y), color=color or LINE, width=width, dashes="[2 2] 0" if dashed else None)

    def section(self, title, need: float = 60):
        """need = room for the content that follows, so a heading never sits alone at the foot of a page."""
        self.need(need + 40)
        self.n_sec = getattr(self, "n_sec", 0) + 1
        self.y += 14
        self.rule(width=2.2, color=INK, dashed=False)
        self.y += 14
        self.page.draw_rect(pymupdf.Rect(M, self.y - 7, M + 7, self.y), color=None, fill=ACCENT)
        self.text(M + 13, self.y, f"{self.n_sec:02d}", 8, "m", INK3)
        self.text(M + 34, self.y, title.upper(), 11, "b", INK)
        self.y += 7
        self.rule()
        self.y += 14


def _chapter(d: _Doc, kicker: str, title: str):
    """Brutal chapter opener: mono kicker, heavy rule, oversized title."""
    d.text(M, d.y + 10, f"BACKTEST FACTORY  /  {kicker}", 7.5, "m", INK)
    d.y += 22
    d.rule(width=2.2, color=INK, dashed=False)
    d.y += 34
    d.text(M - 2, d.y, title.upper(), 30, "b")
    d.page.draw_rect(pymupdf.Rect(W - M - 14, d.y - 22, W - M, d.y - 8), color=None, fill=ACCENT)
    d.y += 2


def _kpi_grid(d: _Doc, items: List[tuple], cols: int = 4):
    cw = (W - 2 * M) / cols
    for i, (label, value, color) in enumerate(items):
        if i % cols == 0:
            if i:
                d.y += 40 - 0
            d.need(40)
        x = M + (i % cols) * cw
        d.page.draw_rect(pymupdf.Rect(x, d.y - 10, x + cw, d.y + 30), color=INK, width=0.8)
        d.text(x + 8, d.y + 1, label.upper(), 6.4, "m", INK3)
        d.text(x + 8, d.y + 22, value, 15, "b", color)
    d.y += 40


def _line_chart(d: _Doc, series: List[tuple], h: float = 150, fmt=lambda v: f"{v:.0f}%", fill_first=False,
                dates: Optional[Sequence[str]] = None, zero: Optional[float] = None):
    """series: [(values, color, dashed)]; values already in display units."""
    d.need(h + 30)
    x0, x1, y0, y1 = M + 34, W - M, d.y, d.y + h
    vals = [v for s in series for v in s[0] if v is not None and math.isfinite(v)]
    if not vals:
        return
    lo, hi = min(vals), max(vals)
    if zero is not None:
        lo, hi = min(lo, zero), max(hi, zero)
    span = (hi - lo) or 1.0
    Y = lambda v: y1 - (v - lo) / span * (y1 - y0)
    for k in range(5):  # grid + y labels
        v = lo + span * k / 4
        d.page.draw_line((x0, Y(v)), (x1, Y(v)), color=LINE, width=0.4)
        d.text(x0 - 4, Y(v) + 2.5, fmt(v), 6.5, "m", INK3, align="right")
    for vals_, color, dashed in series:
        n = len(vals_)
        step = max(1, n // 600)
        pts = [(x0 + i / max(1, n - 1) * (x1 - x0), Y(vals_[i])) for i in range(0, n, step) if vals_[i] is not None]
        if len(pts) < 2:
            continue
        if fill_first and vals_ is series[0][0]:
            base = Y(zero if zero is not None else lo)
            sh = d.page.new_shape()
            sh.draw_polyline([(pts[0][0], base)] + pts + [(pts[-1][0], base)])
            sh.finish(color=None, fill=color, fill_opacity=0.12, closePath=True)
            sh.commit()
        sh = d.page.new_shape()
        sh.draw_polyline(pts)
        sh.finish(color=color, width=1.0, dashes="[2 2] 0" if dashed else None, closePath=False)
        sh.commit()
    if dates:
        for i, al in ((0, "left"), (len(dates) // 2, "center"), (len(dates) - 1, "right")):
            x = x0 + i / max(1, len(dates) - 1) * (x1 - x0)
            d.text(x, y1 + 11, dates[i], 6.5, "m", INK3, align=al)
    d.y = y1 + 24


def _fan_chart(d: _Doc, x: Sequence[float], bands: Dict[str, Sequence[float]], real: Optional[Sequence[float]] = None,
               h: float = 170, fmt=lambda v: f"${v:,.0f}", xlabel: str = ""):
    """Percentile fan: p5-p95 outer band, p25-p75 inner band, p50 line, optional real path."""
    d.need(h + 34)
    x0, x1, y0, y1 = M + 46, W - M, d.y, d.y + h
    allv = [v for k in ("p5", "p95") for v in bands.get(k, []) if v is not None] + [v for v in (real or []) if v is not None]
    if not allv or not x:
        return
    lo, hi = min(allv), max(allv)
    span = (hi - lo) or 1.0
    xa, xb = min(x), max(x)
    X = lambda t: x0 + (t - xa) / ((xb - xa) or 1) * (x1 - x0)
    Y = lambda v: y1 - (v - lo) / span * (y1 - y0)
    for k in range(5):
        v = lo + span * k / 4
        d.page.draw_line((x0, Y(v)), (x1, Y(v)), color=LINE, width=0.4)
        d.text(x0 - 4, Y(v) + 2.5, fmt(v), 6.5, "r", INK3, align="right")
    for a_, b_, op in (("p5", "p95", 0.13), ("p25", "p75", 0.22)):
        A, B = bands.get(a_), bands.get(b_)
        if not A or not B:
            continue
        sh = d.page.new_shape()
        sh.draw_polyline([(X(t), Y(v)) for t, v in zip(x, B)] + [(X(t), Y(v)) for t, v in reversed(list(zip(x, A)))])
        sh.finish(color=None, fill=ACCENT, fill_opacity=op, closePath=True)
        sh.commit()
    for ser, col, wdt, dash in ((bands.get("p50"), ACCENT, 1.3, None), (real, INK, 0.9, "[2 2] 0")):
        if ser:
            sh = d.page.new_shape()
            sh.draw_polyline([(X(t), Y(v)) for t, v in zip(x, ser) if v is not None])
            sh.finish(color=col, width=wdt, dashes=dash, closePath=False)
            sh.commit()
    d.text(x0, y1 + 11, f"{xa:,.0f}", 6.5, "r", INK3)
    d.text(x1, y1 + 11, f"{xb:,.0f} {xlabel}", 6.5, "r", INK3, align="right")
    d.y = y1 + 22
    items = [("5-95%", ACCENT, 0.13), ("25-75%", ACCENT, 0.28)]
    lx = x0
    for lab, col, op in items:
        d.page.draw_rect(pymupdf.Rect(lx, d.y - 6, lx + 14, d.y), color=None, fill=col, fill_opacity=op)
        d.text(lx + 18, d.y, lab, 7, "r", INK2)
        lx += 70
    d.page.draw_line((lx, d.y - 3), (lx + 14, d.y - 3), color=ACCENT, width=1.3)
    d.text(lx + 18, d.y, "Median", 7, "r", INK2)
    if real:
        sh = d.page.new_shape()
        sh.draw_line((lx + 70, d.y - 3), (lx + 84, d.y - 3))
        sh.finish(color=INK, width=0.9, dashes="[2 2] 0")
        sh.commit()
        d.text(lx + 88, d.y, "Actual run", 7, "r", INK2)
    d.y += 14


def _hist_chart(d: _Doc, counts: Sequence[int], edges: Sequence[float], h: float = 110, fmt=lambda v: f"{v:.1f}%",
                colour_of=lambda mid: ACCENT, marks: Sequence[tuple] = ()):
    """Histogram; marks = [(value, colour, label)] vertical reference lines."""
    if not counts:
        return
    d.need(h + 30)
    x0, x1, y0, y1 = M + 30, W - M, d.y, d.y + h
    lo, hi, top = edges[0], edges[-1], max(counts) or 1
    X = lambda v: x0 + (v - lo) / ((hi - lo) or 1) * (x1 - x0)
    d.page.draw_line((x0, y1), (x1, y1), color=LINE, width=0.6)
    for c_, a_, b_ in zip(counts, edges[:-1], edges[1:]):
        if c_:
            d.page.draw_rect(pymupdf.Rect(X(a_) + 0.3, y1 - c_ / top * (y1 - y0), X(b_) - 0.3, y1), color=None,
                             fill=colour_of((a_ + b_) / 2), fill_opacity=0.85)
    for v, col, lab in marks:
        if v is not None and lo <= v <= hi:
            d.page.draw_line((X(v), y0), (X(v), y1), color=col, width=0.9)
            d.text(X(v) + 3, y0 + 7, lab, 6.5, "b", col)
    for v, al in ((lo, "left"), ((lo + hi) / 2, "center"), (hi, "right")):
        d.text(X(v), y1 + 11, fmt(v), 6.5, "r", INK3, align=al)
    d.y = y1 + 22


def _table(d: _Doc, head: List[str], rows: List[List[str]], widths: List[float], size=7.6, colors=None):
    d.need(16 + 13 * min(len(rows), 4))
    xs, x = [], M
    for w in widths:
        xs.append(x)
        x += w * (W - 2 * M)
    def row(cells, font, color, y):
        for i, c in enumerate(cells):
            right = i > 0
            xx = xs[i] + widths[i] * (W - 2 * M) - 4 if right else xs[i]
            col = color(i, c) if callable(color) else color
            d.text(xx, y, c, size, font, col, align="right" if right else "left")
    row([str(h).upper() for h in head], "m", INK3, d.y)
    d.y += 5
    d.rule(width=1.4, color=INK, dashed=False)
    d.y += 12
    for k, r in enumerate(rows):
        d.need(14)
        row(r, "r", colors or INK, d.y)
        d.y += 5
        if k < len(rows) - 1:
            d.rule()
        d.y += 9
    d.y += 4


def _in100(pct: float) -> str:
    """Natural frequency with honest rounding: 0 -> None of the, 0.4 -> Fewer than 1 in 100, 23.4 -> About 23 in 100."""
    if pct <= 0:
        return "None of the"
    if pct < 1:
        return "Fewer than 1 in 100"
    if pct >= 100:
        return "All of the"
    if pct > 99:
        return "More than 99 in 100"
    return f"About {pct:.0f} in 100"


def _signed(i, c):
    if i == 0 or not c or c == "–":
        return INK
    return NEG if c.lstrip().startswith("-") else POS


def build_report(p: Dict[str, Any]) -> bytes:
    """p: {label, dataset{instrument,timeframe,start,end,bars}, metrics, verdict, analytics, confidence, montecarlo}"""
    _theme(p.get("theme") or "light")
    d = _Doc()
    d.new_page()
    m, a, v = p.get("metrics") or {}, p.get("analytics") or {}, p.get("verdict") or {}
    c, mc, ds = p.get("confidence") or {}, p.get("montecarlo"), p.get("dataset") or {}

    # header band
    d.text(M, d.y + 10, "BACKTEST FACTORY  /  REPORT", 7.5, "m", INK)
    d.text(W - M, d.y + 10, _dt.datetime.now().strftime("%Y-%m-%d  %H:%M"), 7.5, "m", INK3, align="right")
    d.y += 22
    d.rule(width=2.2, color=INK, dashed=False)
    d.y += 34
    d.text(M, d.y, (p.get("label") or "Strategy backtest")[:48].upper(), 24, "b")
    d.y += 16
    meta = f"{ds.get('instrument', '')}   /   {ds.get('timeframe', '')}   /   {ds.get('start', '')} TO {ds.get('end', '')}   /   {ds.get('bars', '')} BARS"
    d.text(M, d.y, meta, 7.5, "m", INK2)
    d.y += 66
    ret = m.get("total_return_pct")
    d.text(M - 3, d.y, _pct(ret, 2, True), 64, "b", POS if (ret or 0) >= 0 else NEG)
    d.text(W - M, d.y - 50, "NET RETURN", 7.5, "m", INK3, align="right")
    d.text(W - M, d.y - 36, f"SHARPE {_num(m.get('sharpe_ratio'))}", 9, "b", INK, align="right")
    d.text(W - M, d.y - 22, f"MAX DD {_pct(-(m.get('max_drawdown_pct') or 0), 1)}", 9, "b", NEG if (m.get('max_drawdown_pct') or 0) >= 25 else WARN if (m.get('max_drawdown_pct') or 0) >= 10 else POS, align="right")
    d.text(W - M, d.y - 8, f"{m.get('total_trades') or 0:,} TRADES", 9, "b", INK, align="right")
    d.y += 22

    # verdict banner
    if v and not v.get("error"):
        tone = v.get("colour", "warn")
        col = {"pos": POS, "warn": WARN, "neg": NEG}.get(tone, WARN)
        top = d.y
        d.y += 18
        d.text(M + 20, d.y, v.get("label", "").upper(), 14, "b", col)
        d.y = d.wrap(M + 20, d.y + 15, v.get("sentence", ""), W - 2 * M - 34, 9, "r", INK)
        d.page.draw_rect(pymupdf.Rect(M, top, W - M, d.y + 4), color=None, fill=SOFT.get(tone, SOFT["warn"]), overlay=False)
        d.page.draw_rect(pymupdf.Rect(M, top, W - M, d.y + 4), color=col, width=1.6)
        d.page.draw_rect(pymupdf.Rect(M, top, M + 8, d.y + 4), color=None, fill=col)
        d.y += 16

    d.section("Performance")
    sr = m.get("sharpe_ratio")
    tier = lambda x, good, ok, up=True: INK if x is None else (POS if (x >= good if up else x < good) else WARN if (x >= ok if up else x < ok) else NEG)
    pf_, dd_ = m.get("profit_factor"), m.get("max_drawdown_pct")
    _kpi_grid(d, [
        ("Net return", _pct(m.get("total_return_pct"), 2, True), POS if (m.get("total_return_pct") or 0) >= 0 else NEG),
        ("CAGR", _pct(m.get("cagr_pct"), 1, True), INK),
        ("Buy & hold", _pct(m.get("benchmark_return_pct"), 2, True), INK3),
        ("Net profit", _money(m.get("net_profit")), INK),
        ("Sharpe", _num(sr), tier(sr, 1.0, 0.0)), ("Sortino", _num(m.get("sortino_ratio")), INK),
        ("Max drawdown", _pct(-(dd_ or 0), 2), tier(dd_, 10, 25, up=False)), ("Calmar", _num(m.get("calmar_ratio")), INK),
        ("Profit factor", _num(pf_), tier(pf_, 1.5, 1.0)), ("Win rate", _pct(m.get("win_rate_pct"), 1), INK),
        ("Trades", f"{m.get('total_trades') or 0:,}", INK), ("Avg trade", _money(m.get("avg_trade")), INK),
    ])

    if a.get("wealth"):
        d.section("Equity vs buy & hold")
        _line_chart(d, [([(x - 1) * 100 if x is not None else None for x in a["wealth"]], ACCENT, False),
                        ([(x - 1) * 100 if x is not None else None for x in a.get("benchmark_wealth") or []], INK3, True)],
                    h=160, fill_first=True, dates=a.get("dates"), zero=0)
        d.page.draw_line((M + 34, d.y - 2), (M + 52, d.y - 2), color=ACCENT, width=1.4)
        d.text(M + 56, d.y, "Strategy", 7, "r", INK2)
        sh = d.page.new_shape()
        sh.draw_line((M + 110, d.y - 2), (M + 128, d.y - 2))
        sh.finish(color=INK3, width=1.0, dashes="[2 2] 0")
        sh.commit()
        d.text(M + 132, d.y, "Buy & hold", 7, "r", INK2)
        d.y += 10
        d.section("Drawdown", need=120)
        _line_chart(d, [([x * 100 if x is not None else None for x in a["drawdown"]], NEG, False)], h=90,
                    fill_first=True, dates=a.get("dates"), zero=0)

    # strengths / weaknesses
    if v and v.get("strengths") is not None:
        d.section("Đánh giá")
        colw = (W - 2 * M - 16) / 2
        top = d.y
        yl = top
        d.page.draw_rect(pymupdf.Rect(M, yl - 9, M + 74, yl + 4), color=None, fill=POS); d.text(M + 6, yl, "ĐIỂM SÁNG", 8, "b", BG)
        yl += 14
        for f in v.get("strengths", []) or [{"title": "Không có theo ngưỡng hiện tại", "evidence": ""}]:
            yl = d.wrap(M, yl, f["title"], colw, 8.4, "b")
            if f.get("evidence"):
                yl = d.wrap(M, yl, f["evidence"], colw, 7.4, "r", INK2)
            yl += 5
        yr = top
        d.page.draw_rect(pymupdf.Rect(M + colw + 16, yr - 9, M + colw + 16 + 74, yr + 4), color=None, fill=NEG); d.text(M + colw + 16 + 6, yr, "ĐIỂM TỐI", 8, "b", BG)
        yr += 14
        for f in v.get("weaknesses", []) or [{"title": "Không có theo ngưỡng hiện tại", "evidence": ""}]:
            yr = d.wrap(M + colw + 16, yr, f["title"], colw, 8.4, "b")
            if f.get("evidence"):
                yr = d.wrap(M + colw + 16, yr, f["evidence"], colw, 7.4, "r", INK2)
            yr += 5
        d.y = max(yl, yr) + 4
        fixes = v.get("fixes") or []
        if fixes:
            d.need(30)
            d.page.draw_rect(pymupdf.Rect(M, d.y - 9, M + 96, d.y + 4), color=INK, width=1.2); d.text(M + 6, d.y, "NÊN CẢI THIỆN", 8, "b", INK)
            d.y += 13
            for i, fx in enumerate(fixes, 1):
                d.need(14)
                d.y = d.wrap(M, d.y, f"{i}. {fx['do']}", W - 2 * M, 8, "r", INK)

    # monthly + annual
    mh = a.get("monthly_heatmap") or {}
    if mh.get("years"):
        d.section("Monthly returns (%)")
        mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        rows = []
        for y, vals in zip(mh["years"], mh["values"]):
            yr = 1.0
            for x in vals:
                yr *= 1 + (x or 0)
            rows.append([str(y)] + ["" if x is None else f"{x * 100:.1f}" for x in vals] + [f"{(yr - 1) * 100:.1f}"])
        _table(d, ["Year"] + mon + ["Year"], rows, [0.08] + [0.071] * 12 + [0.068], 7, colors=_signed)
    an = a.get("annual") or {}
    if an.get("years"):
        d.section("Annual returns")
        _table(d, ["Year", "Strategy", "Buy & hold", "Difference"],
               [[str(y), _pct(None if s is None else s * 100, 1, True), _pct(None if b is None else b * 100, 1, True),
                 _pct(None if s is None or b is None else (s - b) * 100, 1, True)]
                for y, s, b in zip(an["years"], an.get("strategy") or [], an.get("benchmark") or [None] * len(an["years"]))], [0.25, 0.25, 0.25, 0.25], colors=_signed)

    cr = a.get("crises") or []
    if cr:
        d.section("Stress windows", need=30 + 13 * len(cr))
        _table(d, ["Window", "Strategy", "Buy & hold", "Strategy max DD"],
               [[str(c_.get("name", "")), *(_pct(None if c_.get(k) is None else c_[k] * 100, 1, k != "strategy_dd")
                                             for k in ("strategy", "benchmark", "strategy_dd"))] for c_ in cr], [0.4, 0.2, 0.2, 0.2], colors=_signed)

    # risk
    dm, vm, dist = a.get("drawdown_metrics") or {}, a.get("var_models") or {}, a.get("distribution") or {}
    if dm or vm:
        d.section("Risk")
        rows = [["Daily VaR 95% (historical)", _pct(None if vm.get("historical") is None else vm["historical"] * 100, 2)],
                 ["Daily CVaR 95% (historical)", _pct(None if vm.get("cvar_historical") is None else vm["cvar_historical"] * 100, 2)],
                 ["Ulcer index", _num(dm.get("ulcer_index"))],
                 ["CDaR 95%", _pct(None if dm.get("cdar95") is None else dm["cdar95"] * 100, 1)],
                 ["Expected max drawdown (random paths)", _pct(None if dm.get("expected_mdd") is None else dm["expected_mdd"] * 100, 1)],
                 ["Daily return skew / excess kurtosis", f"{_num(dist.get('skew'))} / {_num(dist.get('kurt'))}"],
                 ["Worst / best day", f"{_pct(None if dist.get('worst') is None else dist['worst'] * 100, 2)} / {_pct(None if dist.get('best') is None else dist['best'] * 100, 2)}"]]
        _table(d, ["Measure", "Value"], rows, [0.7, 0.3])

    # statistical confidence
    if c:
        d.section("Statistical confidence")
        ci = c.get("sharpe_ci95")
        _table(d, ["Measure", "Value"], [
            ["Sharpe (daily, annualised)", _num(c.get("sharpe"))],
            ["Sharpe 95% interval (bootstrap)", f"{_num(ci[0])} to {_num(ci[1])}" if ci else "–"],
            ["Probabilistic Sharpe (true Sharpe > 0)", _pct(m.get("psr_pct"), 1)],
            ["Years of data / needed for 95% confidence", f"{_num(c.get('years'))} / {_num(c.get('min_track_record_years'))}"],
            ["Sharpe after correcting for configurations tried", _num(c.get("haircut_sharpe"))],
        ], [0.7, 0.3])

    ts, wc = a.get("trade_stats") or {}, a.get("win_ci") or {}
    if ts.get("n"):
        d.section("Trades")
        w = wc.get("wilson") or [None, None]
        _table(d, ["Measure", "Value"], [
            ["Expectancy per trade (95% interval)", f"{_money(ts.get('expectancy'))} ± {_money(None if ts.get('expectancy_se') is None else 1.96 * ts['expectancy_se'])}"],
            ["Win rate (95% interval)", f"{_pct(None if wc.get('p') is None else wc['p'] * 100)} ({_pct(None if w[0] is None else w[0] * 100)} to {_pct(None if w[1] is None else w[1] * 100)})"],
            ["Payoff ratio (avg win / avg loss)", _num(ts.get("payoff"))],
            ["Cost per trade / gross per trade", f"{_money(ts.get('cost_per_trade'))} / {_money(ts.get('gross_per_trade'))}"],
            ["Largest win share of gross profit", _pct(m.get("largest_win_pct_of_gross"), 1)],
            ["Max consecutive wins / losses", f"{m.get('max_consecutive_wins', '–')} / {m.get('max_consecutive_losses', '–')}"],
        ], [0.7, 0.3])
    tr_ = a.get("trades") or {}
    ph = tr_.get("pnl_hist") or {}
    if ph.get("counts"):
        d.section("Distribution of trade P&L", need=130)
        _hist_chart(d, ph["counts"], ph["edges"], h=100, fmt=_money, colour_of=lambda mid: POS if mid >= 0 else NEG,
                    marks=[(0, INK3, "0"), (ph.get("mean"), ACCENT, "Mean")])
    cp = tr_.get("cum_pnl") or {}
    if cp.get("pnl"):
        d.section("Cumulative P&L by trade", need=150)
        lbl = [_dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%d") for t in cp["time"]] if cp.get("time") else None
        _line_chart(d, [(cp["pnl"], ACCENT, False), (tr_.get("cum_cost") or [], NEG, True)], h=120, fmt=_money,
                    fill_first=True, dates=lbl, zero=0)
        d.text(M + 34, d.y - 4, "Solid: cumulative net P&L.  Dashed: cumulative costs paid.", 7, "r", INK2)
        d.y += 8

    # ---- analytics page
    R = a.get("rolling") or {}
    if a.get("dates") and R.get("sharpe"):
        d.new_page()
        _chapter(d, "ANALYTICS", "Stability & regimes")
        sb, sf = a.get("sharpe_bands") or {}, a.get("sharpe_full") or {}
        d.section(f"Rolling Sharpe, {R.get('window')}-day window (dashed: 95% band)")
        _line_chart(d, [(R["sharpe"], ACCENT, False), (sb.get("lo") or [], INK3, True), (sb.get("hi") or [], INK3, True)],
                    h=64, fmt=lambda v: f"{v:.1f}", dates=a["dates"], zero=0)
        if sf.get("sr") is not None:
            d.y = d.wrap(M, d.y, f"Full-sample Sharpe {sf['sr']:.2f} ± {1.96 * (sf.get('se') or 0):.2f} (95%, Mertens 2002 standard error). "
                         "Where the band covers zero, that window's Sharpe cannot be told apart from luck.", W - 2 * M, 7.4, "r", INK2) + 4
        d.section("Rolling volatility, annualised (solid: rolling window, dashed: EWMA)")
        _line_chart(d, [([None if x is None else x * 100 for x in R.get("volatility", [])], ACCENT, False),
                        ([None if x is None else x * 100 for x in (a.get("ewma_vol") or [])], INK3, True)],
                    h=46, fmt=lambda v: f"{v:.0f}%", dates=a["dates"])
        dist = a.get("distribution") or {}
        if dist.get("counts"):
            d.section("Distribution of daily returns")
            _hist_chart(d, dist["counts"], [e * 100 for e in dist["edges"]], h=52, fmt=lambda v: f"{v:.1f}%",
                        colour_of=lambda mid: POS if mid >= 0 else NEG,
                        marks=[(None if dist.get("var95") is None else dist["var95"] * 100, NEG, "VaR 95%"),
                               (None if dist.get("mean") is None else dist["mean"] * 100, INK, "Mean")])
            jb = dist.get("jb_p")
            d.y = d.wrap(M, d.y, f"Skew {_num(dist.get('skew'))}, excess kurtosis {_num(dist.get('kurt'))}. "
                         + ("Returns are not normally distributed (Jarque-Bera p < 0.05): fat tails make normal-based risk numbers optimistic."
                            if jb is not None and jb < 0.05 else "No strong evidence against normality (Jarque-Bera)."), W - 2 * M, 7.4, "r", INK2) + 4
        hz = a.get("horizons") or []
        if hz:
            d.section("Return by holding period (overlapping windows)", need=30 + 13 * len(hz))
            hci = a.get("horizon_ci") or {}
            _table(d, ["Days", "Mean", "95% CI of mean", "5th pct", "Median", "95th pct", "P(gain)"],
                   [[str(h["days"]), _pct(h["mean"] * 100 if h["mean"] is not None else None, 1, True),
                     (lambda ci: f"{ci[0] * 100:+.1f}% to {ci[1] * 100:+.1f}%" if ci and None not in ci else "–")(hci.get(str(h["days"]))),
                     _pct(h["p5"] * 100, 1, True), _pct(h["p50"] * 100, 1, True), _pct(h["p95"] * 100, 1, True),
                     _pct(h["win"] * 100, 0)] for h in hz], [0.1, 0.13, 0.25, 0.13, 0.13, 0.13, 0.13], 7.2)
        rs = a.get("regime_stats") or {}
        if rs:
            d.section("Benchmark regimes (regime known the previous day)", need=22 + 13 * 3)
            _table(d, ["Regime", "Share of days", "Strategy annual return"],
                   [[k, _pct(None if rs[k].get("share") is None else rs[k]["share"] * 100, 0),
                     _pct(None if rs[k].get("ann_return") is None else rs[k]["ann_return"] * 100, 1, True)]
                    for k in ("Bull", "Sideways", "Bear") if k in rs], [0.4, 0.3, 0.3], colors=_signed)
    # ---- Monte Carlo page
    if mc:
        d.new_page()
        _chapter(d, "MONTE CARLO", "What else could happen")
        d.y += 14
        method = {"trade_bootstrap": "trades resampled with replacement", "trade_shuffle": "trade order shuffled",
                  "block_bootstrap": "synthetic markets from blocks of real returns", "random_walk": "synthetic random-walk markets",
                  "normal_random_walk": "synthetic normal random-walk markets", "brownian": "synthetic Brownian markets",
                  "gbm": "synthetic geometric Brownian markets"}.get(mc.get("method"), mc.get("method") or "")
        d.y = d.wrap(M, d.y, f"{mc.get('n_sims', '')} simulated paths ({method}). Each path is one alternative history built from "
                     "the same edge; the spread shows how much of the result could be luck of ordering.", W - 2 * M, 8, "r", INK2) + 2
        fan = mc.get("fan") or {}
        if fan.get("x") and fan.get("bands"):
            d.section("Equity paths: percentile fan")
            _fan_chart(d, fan["x"], fan["bands"], h=180, xlabel=mc.get("x_axis", "") + "s" if mc.get("x_axis") else "")
        dh = mc.get("dd_hist") or {}
        if dh.get("counts"):
            d.section("Max drawdown across simulations")
            _hist_chart(d, dh["counts"], dh["edges"], h=100, fmt=lambda v: f"{v:.0f}%", colour_of=lambda mid: NEG,
                        marks=[(dh.get("real"), INK, "Actual")])
            if dh.get("pct_worse_than_real") is not None:
                d.y = d.wrap(M, d.y, f"{_in100(dh['pct_worse_than_real'])} simulations had a deeper drawdown than the actual run.",
                             W - 2 * M, 7.6, "r", INK2) + 4
        d.section("Outcome percentiles")
        tr, dd = mc.get("total_return_pct") or {}, mc.get("max_drawdown_pct") or {}
        rows = [["Total return", _pct(tr.get("p5"), 1), _pct(tr.get("p25"), 1), _pct(tr.get("p50"), 1), _pct(tr.get("p75"), 1), _pct(tr.get("p95"), 1)],
                ["Max drawdown", _pct(dd.get("p5"), 1), _pct(dd.get("p25"), 1), _pct(dd.get("p50"), 1), _pct(dd.get("p75"), 1), _pct(dd.get("p95"), 1)]]
        if isinstance(mc.get("sharpe_ratio"), dict):
            s_ = mc["sharpe_ratio"]
            rows.append(["Sharpe", *[_num(s_.get(k)) for k in ("p5", "p25", "p50", "p75", "p95")]])
        _table(d, ["Measure", "5th", "25th", "Median", "75th", "95th"], rows, [0.3, 0.14, 0.14, 0.14, 0.14, 0.14])
        lines = []
        if mc.get("method") == "trade_shuffle":  # same trades, new order: the total is the same in every run
            lines.append("Shuffling keeps the same trades, so every run ends at the same total return; "
                         "the spread above is in the path (drawdown), not in the outcome.")
        elif mc.get("prob_loss_pct") is not None:
            lines.append(f"{_in100(mc['prob_loss_pct'])} simulations ended with a loss.")
        if mc.get("risk_of_ruin_pct") is not None:
            lines.append(f"{_in100(mc['risk_of_ruin_pct'])} simulations hit the ruin drawdown.")
        if mc.get("p_value") is not None:
            lines.append(f"Random-market test p-value {mc['p_value']:.3f}: " + ("random markets rarely match this Sharpe."
                         if mc["p_value"] < 0.05 else "random markets often match this Sharpe, so the edge is doubtful."))
        for t in lines:
            d.need(14)
            d.y = d.wrap(M, d.y, t, W - 2 * M, 8, "r", INK)

    # footer on every page
    n = len(d.doc)
    for i, pg in enumerate(d.doc):
        d.page = pg
        pg.draw_rect(pg.rect, color=None, fill=BG, overlay=False)  # last underlay = bottom of the stack
        d.page.draw_line((M, H - 32), (W - M, H - 32), color=INK, width=1.2)
        d.text(M, H - 19, "Simulated past performance with the costs set in the backtest. Not investment advice.", 6.6, "r", INK3)
        d.text(W - M, H - 18, f"{i + 1:02d} / {n:02d}", 9, "b", INK, align="right")
    try:
        d.doc.subset_fonts()  # embed only the glyphs used (a full system TTF is ~1 MB)
    except Exception:
        pass
    out = d.doc.tobytes(garbage=3, deflate=True)
    d.doc.close()
    return out
