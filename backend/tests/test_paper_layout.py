import os

import pytest

from backend.app.core import paper_layout as pl


def _c(t, x0, size, bottom, font="CMMI10"):
    return {"text": t, "x0": x0, "x1": x0 + size * 0.5, "size": size, "top": bottom - size, "bottom": bottom, "fontname": font}


def test_rebuild_sub_superscripts_and_lost_glyphs():
    line = [_c("r", 0, 10, 100), _c("t", 5, 7, 102.5), _c("=", 12, 10, 100, "unknown"), _c("x", 20, 10, 100),
            _c("2", 25, 7, 96), _c("(cid:16)", 30, 10, 100, "unknown")]
    out = pl.rebuild(line)
    assert out["text"] == "r_{t}= x^{2}[?]" and out["lost"] == 1


def test_equation_number_pattern():
    assert pl.EQNUM.match("(12)") and pl.EQNUM.match("(3a)") and not pl.EQNUM.match("(2010)") and not pl.EQNUM.match("12")
    assert pl.CAPTION.match("Table 3: Results") and pl.CAPTION.match("Table12.") and not pl.CAPTION.match("Table 1 lists the tickers")


PAPER = os.path.join(os.path.dirname(__file__), "../../data/papers/5a36f7c833b1/paper.pdf")


@pytest.mark.skipif(not os.path.exists(PAPER), reason="sample paper not on disk")
def test_baltussen_formulas_and_table6(tmp_path):
    r = pl.analyze(PAPER, str(tmp_path))
    nums = [f["number"] for f in r["formulas"]]
    assert {"(1)", "(2)", "(3)", "(4)", "(5)"} <= set(nums)
    assert all(os.path.exists(tmp_path / f["img"]) for f in r["formulas"])
    t6 = next(t for t in r["tables"] if t["caption"].startswith("Table 6"))
    assert t6["rows"][0][:3] == ["η(rONFH)", "4.21", "3.95"]               # first row of Table 6 as printed
