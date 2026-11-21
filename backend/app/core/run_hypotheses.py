"""Run the pre-registered tests H1-H4 and write data/derived/hypotheses.json (python -m backend.app.core.run_hypotheses)."""
import json, os, time
import pandas as pd
from backend.app.core import hybrid as hy, hypotheses as hp

OUT = "data/derived/hypotheses.json"


def main():
    t0 = time.time()
    A = hy.load_assets(["ES", "NQ", "GC"])
    g = hy.run_grid(A, combos=[("mop12", "ewma", "equal"), ("mop12", "max", "equal")])
    base, alt = g["pnl"]["mop12|ewma|equal"] / 1e6, g["pnl"]["mop12|max|equal"] / 1e6
    es = A["ES"]["close"]; es_ret = es.diff() / es.iloc[-1]          # 1-contract $PnL / today's notional
    res = {"h1": hp.h1_convexity(base, es_ret.reindex(base.index)), "h2": hp.h2_max_sizing(base, alt)}
    rth = "data/market/futures_1m_rth/"
    frames = {k: hp.intraday_frame(rth + f) for k, f in
              {"ES": "ES_1m_RTH_2017-04-17_to_2026-05-18_NY.csv", "NQ": "NQ_1m_RTH_2017-04-17_to_2026-07-10_NY.csv"}.items()}
    res["h3"] = hp.h3_intraday(frames)
    ofi_path = "data/derived/zn_ofi_10s.csv"
    if os.path.exists(ofi_path) and os.path.getsize(ofi_path) > 1000:
        res["h4"] = hp.h4_ofi(pd.read_csv(ofi_path))
    p = {"H1": res["h1"]["p"], "H2a": res["h2"]["p_tail"], "H2b": res["h2"]["p_noninf"],
         "H3a": res["h3"]["p_a"], "H3b": res["h3"]["p_b"]}
    if "h4" in res:
        p["H4a"] = res["h4"]["p"] if res["h4"]["r2"] > 0.30 else 1.0   # both conditions are part of H4a
    res["holm"] = hp.holm(p)
    res["equity"] = {"dates": [str(d.date()) for d in base.index[::5]],
                     "base": [float(x) for x in base.cumsum().iloc[::5]], "alt": [float(x) for x in alt.cumsum().iloc[::5]]}
    res["window"] = [str(base.index[0].date()), str(base.index[-1].date())]
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w"), default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("equity",)}, default=float)[:3000])


if __name__ == "__main__":
    main()
