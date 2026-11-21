"""One pass over Databento MBO (L3) -> 1-minute features at every data level, so each level can be compared on the
same minutes:
  L3/L2  multi-level OFI, levels 1..5 (Xu, Gould, Howison 2019: CKS e_n applied to the m-th best bid/ask)
  L1     OFI at the best quotes (CKS 2014) and the signed trade tape (aggressor side), quote depth at the best
  bars   1-minute OHLCV built from trades (what a candle chart shows)
The book is rebuilt per instrument; the active contract of a continuous symbol (c.0) is taken from the file's
symbology for each date, so the roll is handled. Only regular hours (09:30-16:00 New York) are written.

Run: python -m backend.app.core.lob_features <mbo.dbn.zst> <out.csv>
"""
import csv
import sys
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from sortedcontainers import SortedDict

F_LAST = 128
LEVELS = 5
NY = ZoneInfo("America/New_York")


class Book:
    __slots__ = ("orders", "bid", "ask")

    def __init__(self):
        self.orders = {}
        self.bid = SortedDict(); self.ask = SortedDict()

    def _lvl(self, side, px, dq):
        d = self.bid if side == "B" else self.ask
        q = d.get(px, 0) + dq
        if q > 0:
            d[px] = q
        elif px in d:
            del d[px]

    def apply(self, a, side, oid, px, sz):
        if a == "R":
            self.orders.clear(); self.bid.clear(); self.ask.clear()
        elif a == "A" and (side == "B" or side == "A"):
            self.orders[oid] = (side, px, sz); self._lvl(side, px, sz)
        elif a == "C":
            o = self.orders.get(oid)
            if o:
                s, p, q = o; take = min(sz, q)
                self._lvl(s, p, -take)
                if q - take > 0:
                    self.orders[oid] = (s, p, q - take)
                else:
                    del self.orders[oid]
        elif a == "M":
            o = self.orders.get(oid)
            if o:
                s, p, q = o
                self._lvl(s, p, -q); self.orders[oid] = (s, px, sz); self._lvl(s, px, sz)

    def top(self, k=LEVELS):
        nb, na = len(self.bid), len(self.ask)
        if nb < k or na < k:
            return None
        bids = [self.bid.peekitem(-1 - i) for i in range(k)]
        asks = [self.ask.peekitem(i) for i in range(k)]
        if bids[0][0] >= asks[0][0]:
            return None
        return bids, asks


def e_level(b0, a0, b1, a1):
    (pb0, qb0), (pa0, qa0), (pb1, qb1), (pa1, qa1) = b0, a0, b1, a1
    return ((qb1 if pb1 >= pb0 else 0) - (qb0 if pb1 <= pb0 else 0)
            - (qa1 if pa1 <= pa0 else 0) + (qa0 if pa1 >= pa0 else 0))


def active_ids(meta):
    """date -> instrument_id from the continuous-symbol mapping."""
    out = []
    for sym, ivs in meta.mappings.items():
        for iv in ivs:
            out.append((iv["start_date"], iv["end_date"], int(iv["symbol"])))
    return out


def run(src, dst):
    import databento_dbn as dbn
    import zstandard
    f = zstandard.ZstdDecompressor().stream_reader(open(src, "rb"))
    dec = dbn.DBNDecoder()
    books = {}; ranges = None
    prev = None; minute = None; acc = None; n_rows = 0; t0 = time.time()
    cols = ["t", "mid0", "mid1"] + [f"ofi{m}" for m in range(1, LEVELS + 1)] + \
           ["depth1", "depth5", "buy_vol", "sell_vol", "open", "high", "low", "close", "volume", "n_q"]
    out = open(dst, "w", newline=""); w = csv.writer(out); w.writerow(cols)

    def flush():
        nonlocal n_rows
        if acc and acc["n_q"] > 0 and acc["open"] is not None and prev is not None:
            mid1 = (prev[0][0][0] + prev[1][0][0]) / 2
            w.writerow([acc["t"], acc["mid0"], mid1] + acc["ofi"] +
                       [acc["d1"] / acc["n_q"], acc["d5"] / acc["n_q"], acc["bv"], acc["sv"],
                        acc["open"], acc["high"], acc["low"], acc["close"], acc["bv"] + acc["sv"] + acc["nv"], acc["n_q"]])
            n_rows += 1

    cur_id = None; cur_day = None; last_id = None; day_open = day_close = 0
    while True:
        b = f.read(1 << 22)
        if not b:
            break
        dec.write(b)
        for r in dec.decode():
            if isinstance(r, dbn.Metadata):
                ranges = active_ids(r); continue
            if type(r).__name__ != "MBOMsg":
                continue
            ts = r.ts_event
            day = ts // 86_400_000_000_000
            if day != cur_day:
                cur_day = day
                d = datetime.fromtimestamp(ts / 1e9, timezone.utc).date()
                cur_id = next((i for s, e, i in ranges if s <= d < e), None)
                if cur_id != last_id:
                    prev = None; last_id = cur_id          # never difference quotes across a roll
                off = datetime(d.year, d.month, d.day, 12, tzinfo=NY).utcoffset().total_seconds()
                base = day * 86_400_000_000_000
                day_open = base + int((570 * 60 - off) * 1e9); day_close = base + int((960 * 60 - off) * 1e9)
            iid = r.instrument_id
            bk = books.get(iid)
            if bk is None:
                bk = books[iid] = Book()
            a = str(r.action); side = str(r.side)
            px = r.price / 1e9 if r.price < 9e18 else 0.0
            if iid != cur_id:
                bk.apply(a, side, r.order_id, px, r.size); continue
            rth = day_open <= ts < day_close
            if a == "T" and rth and acc is not None:
                if side == "B":
                    acc["bv"] += r.size
                elif side == "A":
                    acc["sv"] += r.size
                else:
                    acc["nv"] += r.size
                if acc["open"] is None:
                    acc["open"] = acc["high"] = acc["low"] = px
                acc["high"] = max(acc["high"], px); acc["low"] = min(acc["low"], px); acc["close"] = px
            bk.apply(a, side, r.order_id, px, r.size)
            if not (int(r.flags) & F_LAST):
                continue
            q = bk.top()
            if q is None:
                continue
            m_key = ts // 60_000_000_000
            if m_key != minute:
                flush()
                minute = m_key
                acc = None
                if rth:
                    mid0 = ((prev[0][0][0] + prev[1][0][0]) / 2) if prev else (q[0][0][0] + q[1][0][0]) / 2
                    acc = {"t": m_key * 60, "mid0": mid0, "ofi": [0.0] * LEVELS, "d1": 0.0, "d5": 0.0, "n_q": 0,
                           "bv": 0, "sv": 0, "nv": 0, "open": None, "high": None, "low": None, "close": None}
            if acc is not None and prev is not None and q != prev:
                for m in range(LEVELS):
                    acc["ofi"][m] += e_level(prev[0][m], prev[1][m], q[0][m], q[1][m])
                acc["d1"] += (q[0][0][1] + q[1][0][1]) / 2
                acc["d5"] += sum(x[1] for x in q[0]) / 2 + sum(x[1] for x in q[1]) / 2
                acc["n_q"] += 1
            prev = q
    flush(); out.close()
    print(f"rows {n_rows} sec {round(time.time() - t0)}", file=sys.stderr)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
