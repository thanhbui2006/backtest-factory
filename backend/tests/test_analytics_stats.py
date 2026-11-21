import math

import numpy as np
import pandas as pd
import pytest

from backend.app.core import analytics_stats as S


def test_kupiec_matches_hand_formula():
    n, x, p = 250, 20, 0.05
    pi = x / n
    lr = -2 * ((n - x) * math.log(1 - p) + x * math.log(p)) + 2 * ((n - x) * math.log(1 - pi) + x * math.log(pi))
    k = S.kupiec(n, x, p)
    assert k["lr"] == pytest.approx(lr, rel=1e-5)
    assert S.kupiec(250, 0, 0.05)["lr"] > 0  # zero hits handled (0*log0 = 0)


def test_christoffersen_counts_and_clustered_hits_rejected():
    hits = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0])
    assert S.christoffersen(hits)["counts"] == [3, 2, 2, 1]  # n00, n01, n10, n11
    clustered = np.r_[np.zeros(200), np.ones(10), np.zeros(200)].astype(int)
    assert S.christoffersen(clustered)["p"] < 0.01


def test_var_backtest_has_no_lookahead():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 400))
    bt = S.var_backtest(r, 100)
    assert bt["forecast"][100] == pytest.approx(np.quantile(r[:100], 0.05), rel=1e-5)
    assert bt["forecast"][99] is None and bt["n"] == 300


def test_cornish_fisher_reduces_to_normal_and_flags_invalid():
    assert S.cornish_fisher_z(-1.645, 0, 0) == -1.645
    r = np.random.default_rng(1).normal(0, 0.01, 2000)
    m = S.var_models(r)
    assert m["cf_valid"] and m["cornish_fisher"] == pytest.approx(m["gaussian"], rel=0.05)
    grid = np.linspace(-4, 4, 161)
    assert not np.all(np.diff(S.cornish_fisher_z(grid, 2.0, 1.0)) > 0)  # strong skew, little kurtosis -> invalid


def test_sharpe_se_reduces_to_lo_for_normal():
    r = np.random.default_rng(2).normal(0.001, 0.01, 20000)
    sr = r.mean() / r.std(ddof=1)
    assert S.sr_se(r) == pytest.approx(math.sqrt((1 + sr ** 2 / 2) / len(r)), rel=0.02)


def test_hill_recovers_pareto_index():
    rng = np.random.default_rng(3)
    losses = (rng.pareto(3.0, 20000) + 1) * 0.01
    a = S.hill(-losses)
    assert a["alpha_star"] == pytest.approx(3.0, rel=0.15)


def test_runs_test_hand_case():
    w = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0, 0], bool)  # 6 runs, n1=5, n2=5
    rt = S.runs_test(w)
    assert rt["runs"] == 6 and rt["expected"] == pytest.approx(6.0)
    assert rt["z"] == pytest.approx(0.0)


def test_drawdown_metrics_hand_and_brownian():
    w = np.array([1.0, 1.1, 0.99, 1.21])
    m = S.drawdown_metrics(w, 252, sims=200)
    dd = w / np.maximum.accumulate(w) - 1
    assert m["max_dd"] == pytest.approx(-0.1, rel=1e-5)
    assert m["ulcer_index"] == pytest.approx(math.sqrt(np.mean((dd * 100) ** 2)), rel=1e-5)
    rng = np.random.default_rng(4)
    flat = np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))
    mm = S.drawdown_metrics(flat, 252, sims=400)
    assert math.log1p(mm["expected_mdd"]) == pytest.approx(math.log1p(mm["expected_mdd_zero_drift"]), rel=0.15)


def test_relative_capture_of_half_exposure():
    idx = pd.bdate_range("2020-01-01", periods=500)
    b = pd.Series(np.random.default_rng(5).normal(0, 0.01, 500), index=idx)
    rel = S.relative_stats(0.5 * b, b, 252)
    assert rel["up_beta"] == pytest.approx(0.5) and rel["down_beta"] == pytest.approx(0.5)
    assert rel["up_capture"] == pytest.approx(0.5, rel=0.05) and rel["down_capture"] == pytest.approx(0.5, rel=0.05)


def test_trade_stats_plus():
    tr = [{"pnl": p, "commission": 1.0, "entry_unix": i * 3600, "exit_unix": i * 3600 + 60, "mae": -1, "mfe": 2}
          for i, p in enumerate([10, -5, 10, -5])]
    t = S.trade_stats_plus(tr)
    assert t["expectancy"] == 2.5 and t["payoff"] == 2.0 and t["kelly"] == pytest.approx(0.5 - 0.5 / 2)
    assert t["gross_per_trade"] == 3.5 and t["runs"]["runs"] == 4


def test_bootstrap_ci_contains_point_estimate():
    r = np.random.default_rng(6).normal(0.0005, 0.01, 300)
    ci = S.stationary_bootstrap_horizons(r, [5], reps=100)[5]
    w = np.cumprod(np.r_[1.0, 1 + r])
    est = (w[5:] / w[:-5] - 1).mean()
    assert ci[0] < est < ci[1]


# ---------------------------------------------------------------- P2: Newey-West, Basel, HMM, edge ratio
def _nw_loop(y, x, L):
    """Independent scalar-loop HAC implementation for cross-checking."""
    t = len(y)
    X = np.column_stack([np.ones(t), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    S = np.zeros((2, 2))
    for i in range(t):
        S += e[i] ** 2 * np.outer(X[i], X[i])
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        for i in range(l, t):
            S += w * e[i] * e[i - l] * (np.outer(X[i], X[i - l]) + np.outer(X[i - l], X[i]))
    B = np.linalg.inv(X.T @ X)
    return b, np.sqrt(np.diag(B @ S @ B))


def test_newey_west_matches_loop_and_lag_rule():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.01, 300)
    e = np.convolve(rng.normal(0, 0.01, 302), [1, 0.5, 0.25], "valid")  # autocorrelated errors
    y = 0.0002 + 0.7 * x + e
    o = S.ols_nw(y, x)
    assert o["lag"] == 5  # floor(4 * 3^(2/9)) = floor(5.10)
    b, se = _nw_loop(y, x, 5)
    assert o["beta"] == pytest.approx(b[1]) and o["se_beta"] == pytest.approx(se[1], rel=1e-9)
    assert o["se_alpha"] == pytest.approx(se[0], rel=1e-9)
    assert S.nw_lag(252) == 4 and S.nw_lag(63) == 3


def test_basel_zones():
    idx = pd.bdate_range("2020-01-01", periods=700)
    r = pd.Series(np.random.default_rng(8).normal(0, 0.01, 700), index=idx)
    bl = S.basel_traffic_light(r, 250)
    fc = r.rolling(250).quantile(0.01).shift(1)
    hits = (r < fc)[250:].to_numpy()
    assert bl["current"] == int(hits[-250:].sum())
    assert bl["zone"] == ("green" if bl["current"] <= 4 else "yellow" if bl["current"] <= 9 else "red")


def test_hmm_recovers_two_vol_states_and_is_causal():
    rng = np.random.default_rng(9)
    s = np.repeat([0, 1, 0, 1, 0], 200)
    x = rng.normal(0, np.where(s == 1, 0.03, 0.005))
    mu, sd, P, _ = S.hmm_fit(x)
    assert sd[0] == pytest.approx(0.005, rel=0.15) and sd[1] == pytest.approx(0.03, rel=0.15)
    assert P[0, 0] > 0.97 and P[1, 1] > 0.97
    b = pd.Series(x, index=pd.bdate_range("2015-01-01", periods=len(x)))
    full = S.hmm_regimes(b)
    cut = S.hmm_regimes(b.iloc[:700])
    np.testing.assert_allclose(np.array(full["p_high"][:700], float), np.array(cut["p_high"], float), rtol=1e-6, equal_nan=True)
    p = np.array(full["p_high"][300:], float)
    assert ((p > 0.5) == (s[300:] == 1)).mean() > 0.9


def test_edge_ratio_hand_case():
    tr = [{"qty": 1, "mfe": 100.0, "mae": -50.0}] * 5
    e = S.edge_ratio(tr, [2.0] * 5, point_value=50)  # MFE 2 pts, MAE 1 pt, ATR 2
    assert e["e_ratio"] == pytest.approx(2.0) and e["mfe_atr"] == pytest.approx(1.0)
    assert S.edge_ratio(tr, None, 50)["e_ratio"] is None


# ---------------------------------------------------------------- AFML book examples (ch.15)
def test_afml_strategy_risk_book_examples():
    assert S.implied_sharpe(0.7, 260, 0.005, -0.01) == pytest.approx(1.173, abs=5e-4)
    assert S.implied_sharpe(0.55, 396, 1, -1) == pytest.approx(2.0, abs=5e-3)
    assert S.implied_precision(2, 52, 1, -1) == pytest.approx(0.6336, abs=5e-5)
    p = S.implied_precision(2, 260, 0.005, -0.01)
    assert round(p, 2) == 0.72 and p == pytest.approx(13 / 18, abs=1e-9)  # book ".72"; exact root checked by brentq
    assert S.implied_sharpe(p, 260, 0.005, -0.01) == pytest.approx(2.0, rel=1e-9)  # round trip


def test_hhi_bounds():
    assert S.hhi(np.ones(10)) == pytest.approx(0.0)
    assert S.hhi(np.r_[1.0, np.zeros(9)]) == pytest.approx(1.0)
    assert S.hhi(np.ones(2)) is None


def test_strategy_risk_breakeven_and_failure():
    tr = [{"return_on_equity_pct": v, "entry_unix": i * 86400 * 7, "exit_unix": i * 86400 * 7 + 3600}
          for i, v in enumerate([1.0, -0.5] * 30)]
    s = S.strategy_risk(tr)
    assert s["hit_rate"] == 0.5 and s["breakeven_hit_rate"] == pytest.approx(0.5 / 1.5)
    fails = [x["p_failure"] for x in s["targets"]]
    assert fails == sorted(fails)  # a higher Sharpe target is never easier


def test_episode_quantiles_hand_case():
    w = np.array([1, 1.1, 1.0, 1.2, 1.08, 1.2, 1.3])
    d = [str(x.date()) for x in pd.date_range("2024-01-01", periods=7)]
    e = S.episode_quantiles(w, d, q=1.0)
    assert e["episodes"] == 2 and e["dd_q"] == pytest.approx(0.1) and e["tuw_q_days"] == 2 and not e["last_open"]


# ---------------------------------------------------------------- Probability library additions
def test_ljung_box_hand_formula_and_book_pvalues():
    x = np.random.default_rng(10).normal(size=200)
    lb = S.ljung_box(x, 5)
    xc = x - x.mean()
    rho = [np.sum(xc[k:] * xc[:-k]) / np.sum(xc ** 2) for k in range(1, 6)]
    assert lb["q"] == pytest.approx(200 * 202 * sum(r ** 2 / (200 - k) for k, r in enumerate(rho, 1)), rel=1e-6)
    from scipy import stats
    assert stats.chi2.sf(5.4, 5) == pytest.approx(0.37, abs=0.005)   # Tsay p.25
    assert stats.chi2.sf(14.1, 10) == pytest.approx(0.17, abs=0.005)
    assert S.ljung_box(x)["m"] == 5  # round(ln 200) = 5


def test_arch_lm_detects_vol_clustering():
    rng = np.random.default_rng(11)
    iid = rng.normal(size=1500)
    assert S.arch_lm(iid)["p"] > 0.01
    h, e = np.empty(1500), np.empty(1500)
    h[0] = 1.0
    for t in range(1500):
        if t:
            h[t] = 0.05 + 0.15 * e[t - 1] ** 2 + 0.8 * h[t - 1]
        e[t] = np.sqrt(h[t]) * rng.normal()
    assert S.arch_lm(e)["p"] < 0.001


def test_win_rate_ci_book_values():
    c = S.win_rate_ci(55, 100)
    assert c["wilson"] == pytest.approx([0.452446, 0.643855], abs=1e-6)
    assert c["clopper_pearson"] == pytest.approx([0.447280, 0.649680], abs=1e-6)


def test_kelly_continuous_and_growth():
    r = np.random.default_rng(12).normal(0.0005, 0.01, 2000)
    k = S.kelly_continuous(r, 252)
    m, s2 = r.mean(), r.var(ddof=1)
    assert k["f"] == pytest.approx(m / s2, rel=1e-6)
    assert k["g_full"] == pytest.approx((m * m / s2 / 2) * 252, rel=1e-6)  # = S^2/2 annualised
    assert k["g_half"] == pytest.approx(0.75 * k["g_full"], rel=1e-6)


def test_evt_matches_exponential_tail():
    rng = np.random.default_rng(13)
    r = -rng.exponential(0.01, 200000)  # exponential losses: GPD xi=0, true 99% VaR = 0.01*ln(100)
    e = S.evt_var(r)
    assert abs(e["xi"]) < 0.02
    assert -e["var"] == pytest.approx(0.01 * np.log(100), rel=0.01)
    assert -e["es"] == pytest.approx(0.01 * np.log(100) + 0.01, rel=0.02)  # memoryless: ES = VaR + mean


def test_sqrt_impact_hand_case():
    tr = [{"qty": 2, "entry_price": 100.0, "pnl": 10.0, "commission": 0.0}]
    out = S.sqrt_impact(tr, [0.03], [0.01], point_value=1.0)  # 1 * 3% * sqrt(1%) = 30 bp per side
    assert out["per_trade"] == pytest.approx(2 * 0.003 * 200)
