from backend.app.core import paper_local as pl

TXT = """
[page 1]
Trend following in futures
Abstract
We study time-series momentum on equity, bond and commodity futures from 1985 to 2015. A 12-month
lookback earns a Sharpe ratio of 1.10 with t-statistic 4.21. Time series momentum is robust.
1 Introduction
[page 2]
The 12-month signal and a 1-month reversal. Returns r_t = P_t / P_{t-1} - 1 (1)
http://example.com = x
[page 3]
References
Moskowitz time-series momentum momentum momentum carry carry carry
"""


def test_reads_family_lookback_metrics_and_stops_at_references():
    r = pl.read(TXT)
    assert r["families"][0]["family"] == "trend" and r["families"][0]["evidence"]
    assert r["lookbacks"][0]["bars"] == 252 and r["lookbacks"][0]["count"] == 2
    assert {"kind": "Sharpe", "value": 1.10} .items() <= r["metrics"][0].items()
    assert any(m["kind"] == "t-stat" and m["value"] == 4.21 for m in r["metrics"])
    assert r["period"] == "1985–2015" and r["refs_from"] == 3
    assert not r["unsupported"]                                    # 'carry' only appears in the references
    assert [f["text"] for f in r["formulas"]] == ["The 12-month signal and a 1-month reversal. Returns r_t = P_t / P_{t-1} - 1 (1)"] or \
        any("r_t = P_t" in f["text"] for f in r["formulas"])
    assert all("http" not in f["text"] for f in r["formulas"])
    seeds = {(s["block"], tuple(s["params"].values())) for s in r["seeds"]}
    assert ("tsmom", (252,)) in seeds and ("meanrev_z", (252,)) not in seeds   # reversal is not seeded with 12 months
