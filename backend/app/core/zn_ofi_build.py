"""Build 10-second CKS OFI rows for ZN from the Databento MBO file (run once: python -m backend.app.core.zn_ofi_build)."""
import csv, sys, time
import databento_dbn as dbn, zstandard
from backend.app.core.ofi import bucketize

SRC = "data/market/futures_1m/ZN_mbo_2025-05-10_to_2025-05-22.dbn.zst"
OUT = "data/derived/zn_ofi_10s.csv"
TICK = 1 / 64


def rth(ts_ns):            # 8:20-15:00 Chicago = 13:20-20:00 UTC in May (CDT)
    s = (ts_ns // 1_000_000_000) % 86400
    return 13 * 3600 + 20 * 60 <= s < 20 * 3600


def events():
    f = zstandard.ZstdDecompressor().stream_reader(open(SRC, "rb"))
    dec = dbn.DBNDecoder()
    while True:
        b = f.read(1 << 22)
        if not b:
            break
        dec.write(b)
        for r in dec.decode():
            if type(r).__name__ != "MBOMsg":
                continue
            yield (r.ts_event, str(r.action), str(r.side), r.order_id,
                   r.price / 1e9 if r.price < 9e18 else 0.0, r.size, int(r.flags))


if __name__ == "__main__":
    t = time.time(); n = 0
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["t", "ofi", "dp_ticks", "depth", "trade_imb", "n"])
        w.writeheader()
        for row in bucketize(events(), TICK, 10, keep=rth):
            w.writerow(row); n += 1
    print("rows", n, "sec", round(time.time() - t), file=sys.stderr)
