from backend.app.core import lob_features as lf


def test_book_top_levels_and_e_level():
    b = lf.Book()
    for i, (s, p, q) in enumerate([("B", 100, 5), ("B", 99, 3), ("B", 98, 2), ("B", 97, 1), ("B", 96, 4),
                                   ("A", 101, 6), ("A", 102, 2), ("A", 103, 1), ("A", 104, 1), ("A", 105, 9)]):
        b.apply("A", s, i, p, q)
    bids, asks = b.top()
    assert bids[0] == (100, 5) and bids[4] == (96, 4) and asks[0] == (101, 6) and asks[4] == (105, 9)
    b.apply("C", "B", 0, 100, 5)                      # best bid removed: level 1 becomes 99
    bids2, asks2 = b.top(4)
    assert bids2[0] == (99, 3)
    assert lf.e_level(bids[0], asks[0], bids2[0], asks2[0]) == -5     # bid price down: -old queue
    b.apply("M", "A", 5, 100.5, 6)                    # ask modified to a better price
    assert b.top(4)[1][0] == (100.5, 6)
    assert b.top(6) is None                           # fewer than 6 levels on the bid side now
