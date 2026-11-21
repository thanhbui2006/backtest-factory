"""Formulas and tables from the PDF's character positions (pdfplumber), not its text layer.

Why: many papers' text layers lose math glyphs (fonts without a Unicode map show as (cid:N)) and flatten
sub/superscripts. Two outputs per item, so nothing is guessed:
  - an image cropped from the page at the item's bounding box: the exact formula/table as printed (always right);
  - a text rebuild from positions: characters smaller than the line's body size and raised above / dropped below
    its baseline become ^{...} / _{...}; a glyph with no Unicode map becomes [?] and is counted, never guessed.
Formula = a line ending with an equation number "(n)" at the right margin, plus the adjacent lines that belong to the
same display (math fonts or lost glyphs, within 1.6 line heights). Table = a "Table N" caption and the rows under it
that hold at least two numbers, up to the next caption."""
import os
import re
from collections import Counter
from typing import Any, Dict, List

EQNUM = re.compile(r"^\(\d{1,3}[a-z]?\)$")
MATHFONT = re.compile(r"CM(MI|SY|EX|R)|Math|Sym|MSBM|MSAM|unknown|Euclid|Mathematica", re.I)
CAPTION = re.compile(r"^\s*Table\s*([A-Z]?\d+[a-z]?)\s*[:.]", re.I)
NUM = re.compile(r"^[−\-–]?\(?\d+(?:[.,]\d+)?\)?%?\**$")


def _lines(chars, tol=2.0):
    rows: List[List[dict]] = []
    for c in sorted(chars, key=lambda c: (round(c["top"]), c["x0"])):
        if rows and abs(rows[-1][0]["top"] - c["top"]) <= tol and c["size"] >= 0.85 * rows[-1][0]["size"]:
            rows[-1].append(c)
        elif rows and abs((rows[-1][0]["bottom"]) - c["bottom"]) <= tol * 3 and c["size"] < 0.85 * rows[-1][0]["size"] \
                and rows[-1][0]["top"] - 6 <= c["top"] <= rows[-1][0]["bottom"] + 2:
            rows[-1].append(c)                                      # a script char belongs to the line it sits on
        else:
            rows.append([c])
    return [sorted(r, key=lambda c: c["x0"]) for r in rows]


def _is_lost(c) -> bool:
    return c["text"].startswith("(cid:")


def rebuild(line: List[dict]) -> Dict[str, Any]:
    """Text of one line with ^{} / _{} from size and vertical offset; lost glyphs as [?]."""
    body = Counter(round(c["size"], 1) for c in line).most_common(1)[0][0]
    base = Counter(round(c["bottom"], 0) for c in line if round(c["size"], 1) == body).most_common(1)[0][0]
    out, mode, lost, prev = [], None, 0, None
    for c in line:
        t = "[?]" if _is_lost(c) else c["text"]
        lost += _is_lost(c)
        small = c["size"] < 0.85 * body
        m = None if not small else ("^" if c["bottom"] < base - 0.25 * body else "_")
        if prev is not None and c["x0"] - prev["x1"] > 0.25 * body and m == mode:
            t = " " + t
        if m != mode:
            if mode:
                out.append("}")
            if m:
                out.append(m + "{")
            mode = m
        out.append(t)
        prev = c
    if mode:
        out.append("}")
    return {"text": "".join(out).strip(), "lost": lost}


def _mathy(line) -> float:
    return sum(bool(MATHFONT.search(c.get("fontname", ""))) or _is_lost(c) or c["text"] in "=∑Σσµμβλθ×√≤≥∂∫" for c in line) / len(line)


def _words(line, gap=2.5):
    ws, cur = [], [line[0]]
    for a, b in zip(line, line[1:]):
        if b["x0"] - a["x1"] > gap:
            ws.append(cur); cur = []
        cur.append(b)
    ws.append(cur)
    return [("".join(c["text"] for c in w), w[0]["x0"], w[-1]["x1"]) for w in ws]


def _crop(page, bbox, path, res=150):
    x0, top, x1, bottom = bbox
    x0, top = max(0, x0), max(0, top)
    x1, bottom = min(page.width, x1), min(page.height, bottom)
    page.crop((x0, top, x1, bottom)).to_image(resolution=res).save(path)


def analyze(pdf_path: str, out_dir: str, max_pages: int = 80) -> Dict[str, Any]:
    import pdfplumber
    os.makedirs(out_dir, exist_ok=True)
    formulas, tables = [], []
    with pdfplumber.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf.pages[:max_pages], start=1):
            chars = [c for c in page.chars if c["text"].strip()]
            if not chars:
                continue
            lines = _lines(chars)
            # ---- formulas
            used = set()
            for i, ln in enumerate(lines):
                ws = _words(ln)
                if not ws or not EQNUM.match(ws[-1][0]) or ws[-1][1] < 0.7 * page.width or i in used:
                    continue
                if _mathy(ln) < 0.05 and len(ws) < 3:
                    continue
                lo = hi = i
                h = max(c["size"] for c in ln)
                while lo > 0 and ln[0]["top"] - lines[lo - 1][-1]["bottom"] < 1.6 * h and _mathy(lines[lo - 1]) >= 0.15 \
                        and not any(EQNUM.match(w[0]) for w in _words(lines[lo - 1])):
                    lo -= 1
                while hi + 1 < len(lines) and lines[hi + 1][0]["top"] - ln[-1]["bottom"] < 1.6 * h and _mathy(lines[hi + 1]) >= 0.15 \
                        and not any(EQNUM.match(w[0]) for w in _words(lines[hi + 1])):
                    hi += 1
                block = lines[lo:hi + 1]
                used.update(range(lo, hi + 1))
                allc = [c for b in block for c in b]
                bbox = (min(c["x0"] for c in allc) - 4, min(c["top"] for c in allc) - 4,
                        max(c["x1"] for c in allc) + 4, max(c["bottom"] for c in allc) + 4)
                name = f"f{pno}_{len(formulas)}.png"
                _crop(page, bbox, os.path.join(out_dir, name))
                parts = [rebuild([c for c in b if not (EQNUM.match(ws[-1][0]) and c["x0"] >= ws[-1][1] - 0.5)]) if b is ln else rebuild(b)
                         for b in block]
                formulas.append({"page": pno, "number": ws[-1][0], "img": name,
                                 "text": "  ⏎  ".join(p["text"] for p in parts if p["text"]),
                                 "lost_glyphs": sum(p["lost"] for p in parts)})
            # ---- tables
            caps = [(i, CAPTION.match("".join(c["text"] for c in ln) if ln else "")) for i, ln in enumerate(lines)]
            caps = [(i, m) for i, m in caps if m and lines[i][0]["x0"] < 0.6 * page.width]
            for k, (i, m) in enumerate(caps):
                end = caps[k + 1][0] if k + 1 < len(caps) else len(lines)
                rows, last = [], i
                for j in range(i + 1, end):
                    cells = [w[0] for w in _words(lines[j], gap=6)]
                    nums = sum(bool(NUM.match(x.replace("−", "-"))) for x in cells)
                    if nums >= 2:
                        rows.append(cells); last = j
                    elif rows and j - last > 3:
                        break
                if len(rows) < 2:
                    continue
                allc = [c for ln in lines[i:last + 1] for c in ln]
                bbox = (min(c["x0"] for c in allc) - 4, lines[i][0]["top"] - 4,
                        max(c["x1"] for c in allc) + 4, max(c["bottom"] for c in lines[last]) + 4)
                name = f"t{pno}_{len(tables)}.png"
                _crop(page, bbox, os.path.join(out_dir, name))
                cap = rebuild(lines[i])["text"]
                tables.append({"page": pno, "caption": cap[:200], "img": name, "rows": rows[:40],
                               "mentions": [w for w in ("Sharpe", "t-stat", "Return", "Volatility", "Turnover") if w.lower() in cap.lower()]})
    return {"formulas": formulas, "tables": tables}
