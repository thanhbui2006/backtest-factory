"""python -m backend.app.core.run_levels -> data/derived/levels.json (H5, H6 per instrument, Holm over H6)."""
import json
import pandas as pd
from backend.app.core import levels as lv
from backend.app.core.hypotheses import holm

SRC = {"ES": ("data/derived/es_lob_1m.csv", 0.25), "NQ": ("data/derived/nq_lob_1m.csv", 0.25)}


def main():
    out = {}
    for k, (path, tick) in SRC.items():
        d = lv.features(pd.read_csv(path), tick)
        out[k] = {"h5": lv.h5(d), "h6": lv.h6(d), "window": [str(d["day"].min().date()), str(d["day"].max().date())]}
    p = {f"H6 {k} {f}": v["p"] if v["pass"] else 1.0 for k in out for f, v in out[k]["h6"]["by_feature"].items()}
    out["holm_h6"] = holm(p)
    out["h5a_all"] = all(out[k]["h5"]["h5a"] for k in SRC); out["h5b_all"] = all(out[k]["h5"]["h5b"] for k in SRC)
    json.dump(out, open("data/derived/levels.json", "w"), default=float, ensure_ascii=False)
    print(json.dumps(out, default=float, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()
