import pytest

from backend.app.core import ofi


def test_e_n_cases_from_cks():
    # bid queue grows at same price: +increase
    assert ofi.e_n(100, 5, 101, 5, 100, 8, 101, 5) == 3
    # bid price up: + new bid queue
    assert ofi.e_n(100, 5, 101, 5, 100.5, 2, 101, 5) == 2
    # bid price down: - old bid queue
    assert ofi.e_n(100, 5, 101, 5, 99.5, 7, 101, 5) == -5
    # ask queue grows at same price: -increase
    assert ofi.e_n(100, 5, 101, 5, 100, 5, 101, 9) == -4
    # ask price down: - new ask queue
    assert ofi.e_n(100, 5, 101, 5, 100, 5, 100.5, 3) == -3
    # ask price up: + old ask queue
    assert ofi.e_n(100, 5, 101, 5, 100, 5, 101.5, 6) == 5


def test_book_and_buckets():
    L = ofi.F_LAST
    sec = 1_000_000_000
    ev = [
        (0, "A", "B", 1, 100.0, 5, L), (1, "A", "A", 2, 101.0, 5, L),
        (2 * sec, "A", "B", 3, 100.0, 3, L),          # +3 bid queue
        (3 * sec, "T", "A", 0, 100.0, 4, 0),          # sell aggressor (no book change)
        (3 * sec, "C", "B", 1, 100.0, 4, L),          # resting bid reduced by 4: -4
        (12 * sec, "A", "B", 4, 100.5, 1, L),         # next bucket: bid up, +1, mid +0.25 tick... in price units
        (25 * sec, "M", "A", 2, 100.75, 5, L),        # ask improves: -5 ; mid moves
    ]
    rows = list(ofi.bucketize(ev, tick=0.25, sec=10))
    assert rows[0]["ofi"] == 3 - 4
    assert rows[0]["trade_imb"] == -4
    assert rows[0]["dp_ticks"] == 0
    assert rows[1]["ofi"] == 1 and rows[1]["dp_ticks"] == pytest.approx(0.25 / 0.25)   # mid 100.5 -> 100.75
