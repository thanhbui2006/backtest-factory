import itertools

import pytest

from backend.app.core.verdict import likelihood_word, per100, verdict

GOOD = {"trades": 250, "net_profit": 50_000.0, "sharpe": 1.6, "years": 5.0, "sharpe_ci": [0.7, 2.5], "psr_pct": 99.0,
        "max_dd_pct": 12.0, "cagr_pct": 18.0, "positive_years": 100.0, "gross_per_trade": 40.0, "cost_per_trade": 5.0,
        "kelly_f": 3.0, "alpha_t": 2.5, "beta": 0.2, "beta_t": 1.0}


def test_clean_strong_strategy():
    v = verdict(GOOD)
    assert v["level"] == "strong" and v["capped_by"] is None and not v["weaknesses"]
    assert len(v["strengths"]) == 3


def test_blocker_beats_everything():
    v = verdict({**GOOD, "lookahead": True})
    assert v["level"] == "invalid" and v["capped_by"] == "lookahead"
    assert v["weaknesses"][0]["polarity"] == "blocker"  # worst first


def test_one_red_caps_two_reds_reject():
    assert verdict({**GOOD, "max_dd_pct": 60.0})["level"] == "high_risk"
    v = verdict({**GOOD, "max_dd_pct": 60.0, "gross_per_trade": 5.5})
    assert v["level"] == "reject" and v["counts"]["red"] == 2


def test_tstat_bands_follow_harvey_liu_zhu():
    ids = lambda x: {f["id"]: f["polarity"] for f in verdict(x)["all"]}
    assert ids({**GOOD, "sharpe": 1.5, "years": 4.0})["tstat"] == "strength"   # t = 3.0
    assert ids({**GOOD, "sharpe": 1.0, "years": 4.0})["tstat"] == "minor"      # t = 2.0
    assert ids({**GOOD, "sharpe": 0.5, "years": 4.0})["tstat"] == "weak"       # t = 1.0


def test_no_edge_evidence_means_unproven_even_without_weakness():
    v = verdict({**GOOD, "sharpe": 0.9, "years": 4.0, "psr_pct": 90.0, "sharpe_ci": None})
    assert v["level"] == "unproven"


def test_oos_failure_is_red_and_efficiency_bands():
    o = {"is_profit": 10_000, "oos_profit": -1, "is_bars": 1000, "oos_bars": 250}
    assert verdict({**GOOD, "oos": o})["level"] == "high_risk"
    f = {x["id"]: x for x in verdict({**GOOD, "oos": {**o, "oos_profit": 1250}})["all"]}["oos"]  # 5/bar vs 10/bar
    assert f["polarity"] == "minor" and "50%" in f["title"]


def test_monte_carlo_natural_frequencies():
    v = verdict(GOOD, {"method": "trade_bootstrap", "prob_loss_pct": 23.4, "risk_of_ruin_pct": 0.0})
    mc = {f["id"]: f for f in v["all"]}["mc_loss"]
    assert "khoảng 23 trên 100" in mc["evidence"] and v["mc_included"]
    assert per100(0.004) == "dưới 1 trên 100" and per100(0.0) == "khoảng 0 trên 100"


def test_likelihood_bands_are_monotone_and_non_overlapping():
    words = [likelihood_word(p / 1000) for p in range(0, 1001)]
    order = ["rất ít khả năng", "ít khả năng", "khả năng ngang nhau", "có khả năng", "rất có khả năng", "gần như chắc chắn"]
    idx = [order.index(w) for w in words]
    assert idx == sorted(idx) and set(words) == set(order)


def test_never_contradicts_itself():
    """Lint: a positive verdict never coexists with a blocker/red, and strengths never contain a weakness."""
    toggles = {"lookahead": True, "max_dd_pct": 60.0, "trades": 10, "net_profit": -5.0, "gross_per_trade": 5.5, "kelly_f": 0.3}
    for k in range(len(toggles) + 1):
        for combo in itertools.combinations(toggles, k):
            v = verdict({**GOOD, **{c: toggles[c] for c in combo}})
            if v["counts"]["blocker"] or v["counts"]["red"]:
                assert v["colour"] != "pos"
            assert all(f["polarity"] == "strength" for f in v["strengths"])
            assert all(f["polarity"] != "strength" for f in v["weaknesses"])


def test_empty_inputs_do_not_crash():
    v = verdict({})
    assert v["level"] in {"high_risk", "unproven", "reject"}


def test_short_history_does_not_claim_yearly_consistency_or_calmar():
    short = {**GOOD, "years": 0.7, "positive_years": 100.0, "year_share": 100.0, "cagr_pct": 53.0, "max_dd_pct": 20.0}
    ids = {f["id"] for f in verdict(short)["all"]}
    assert not ids & {"pos_years", "year_conc", "calmar"}
    assert {"pos_years", "calmar"} <= {f["id"] for f in verdict(GOOD)["all"]}


def test_headline_never_claims_an_edge_that_is_not_proven():
    weak_edge = {**GOOD, "sharpe": 0.5, "years": 2.0, "psr_pct": 70.0, "sharpe_ci": [-0.5, 1.5], "max_dd_pct": 60.0}
    v = verdict(weak_edge)
    assert v["level"] == "high_risk" and v["sentence"].startswith("Rủi ro cao và chưa chứng minh")
    assert verdict({**GOOD, "max_dd_pct": 60.0})["sentence"].startswith("Có lợi thế nhưng rủi ro cao")


def test_mc_ruin_names_the_user_threshold():
    v = verdict(GOOD, {"risk_of_ruin_pct": 34.0, "prob_loss_pct": 37.5, "ruin_dd_pct": 50})
    ev = {f["id"]: f for f in v["all"]}["mc_ruin"]["evidence"]
    assert "khoảng 34 trên 100" in ev and "mức sụt 50%" in ev


def test_shuffle_loss_probability_is_not_evidence():
    """Trade shuffle keeps the same trades, so the final return is the same in every run: P(loss) = 0 says nothing."""
    ids = lambda mc: {f["id"] for f in verdict(GOOD, mc)["all"]}
    assert "mc_loss" not in ids({"method": "trade_shuffle", "prob_loss_pct": 0.0, "risk_of_ruin_pct": 0.0})
    assert "mc_loss" in ids({"method": "trade_bootstrap", "prob_loss_pct": 0.0, "risk_of_ruin_pct": 0.0})
    assert "mc_ruin" in ids({"method": "trade_shuffle", "prob_loss_pct": 0.0, "risk_of_ruin_pct": 30.0})  # order does drive drawdown
