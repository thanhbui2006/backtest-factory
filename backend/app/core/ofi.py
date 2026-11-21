"""Order-flow imbalance (Cont, Kukanov, Stoikov 2014, J. Financial Econometrics 12(1)) from Databento MBO.

Book rebuilt from order-level messages (A add, C cancel, M modify, R clear; T/F do not change the CME book, the
resting order is reduced by the C/M that follows). The best bid/ask is read only at the last message of an exchange
event (flag F_LAST = 128), so intermediate states inside one matching event never count.
Per BBO change n (CKS eq. for e_n):
    e_n = 1{Pb_n >= Pb_{n-1}} qb_n - 1{Pb_n <= Pb_{n-1}} qb_{n-1} - 1{Pa_n <= Pa_{n-1}} qa_n + 1{Pa_n >= Pa_{n-1}} qa_{n-1}
OFI_k = sum of e_n in interval k; dP_k = mid-price change over k in ticks; AD_k = mean of (qb + qa)/2 at BBO updates.
"""
from typing import Dict, Iterable, Iterator, List, Tuple

F_LAST = 128


def e_n(pb0, qb0, pa0, qa0, pb1, qb1, pa1, qa1) -> float:
    return ((qb1 if pb1 >= pb0 else 0) - (qb0 if pb1 <= pb0 else 0)
            - (qa1 if pa1 <= pa0 else 0) + (qa0 if pa1 >= pa0 else 0))


class Book:
    def __init__(self):
        self.orders: Dict[int, Tuple[str, float, int]] = {}
        self.lv = {"B": {}, "A": {}}

    def _lvl(self, side, px, dq):
        d = self.lv[side]; q = d.get(px, 0) + dq
        if q > 0:
            d[px] = q
        else:
            d.pop(px, None)

    def apply(self, action: str, side: str, oid: int, px: float, sz: int):
        if action == "R":
            self.orders.clear(); self.lv = {"B": {}, "A": {}}
        elif action == "A" and side in "BA":
            self.orders[oid] = (side, px, sz); self._lvl(side, px, sz)
        elif action == "C" and oid in self.orders:
            s, p, q = self.orders[oid]
            left = q - sz
            self._lvl(s, p, -min(sz, q))
            if left > 0:
                self.orders[oid] = (s, p, left)
            else:
                del self.orders[oid]
        elif action == "M" and oid in self.orders:
            s, p, q = self.orders[oid]
            self._lvl(s, p, -q); self.orders[oid] = (s, px, sz); self._lvl(s, px, sz)

    def bbo(self):
        b, a = self.lv["B"], self.lv["A"]
        if not b or not a:
            return None
        pb, pa = max(b), min(a)
        return pb, b[pb], pa, a[pa]


def bucketize(events: Iterable[Tuple[int, str, str, int, float, int, int]], tick: float, sec: int = 10,
              keep=lambda ts: True) -> Iterator[Dict[str, float]]:
    """events: (ts_ns, action, side, order_id, price, size, flags) in sequence. Yields one row per interval that
    saw at least one BBO change: ofi, dp_ticks, depth, trade_imb, n_updates."""
    book = Book(); prev = None; cur = None; acc = None
    width = sec * 1_000_000_000
    for ts, action, side, oid, px, sz, flags in events:
        if action == "T" and acc is not None and side in "BA":
            acc["trade_imb"] += sz if side == "B" else -sz
        book.apply(action, side, oid, px, sz)
        if not (flags & F_LAST):
            continue
        q = book.bbo()
        if q is None or q[0] >= q[2]:
            continue                                   # one-sided or crossed (auction): skip
        k = ts // width
        if cur is None or k != cur:
            if acc is not None and acc["n"] > 0 and keep(cur * width):
                mid1 = (prev[0] + prev[2]) / 2
                yield {"t": cur * width, "ofi": acc["ofi"], "dp_ticks": (mid1 - acc["mid0"]) / tick,
                       "depth": acc["depth"] / acc["n"], "trade_imb": acc["trade_imb"], "n": acc["n"]}
            cur = k
            acc = {"ofi": 0.0, "mid0": ((prev[0] + prev[2]) / 2) if prev else (q[0] + q[2]) / 2,
                   "depth": 0.0, "n": 0, "trade_imb": 0.0}
        if prev is not None and q != prev:
            acc["ofi"] += e_n(*prev, *q)
            acc["depth"] += (q[1] + q[3]) / 2
            acc["n"] += 1
        prev = q
