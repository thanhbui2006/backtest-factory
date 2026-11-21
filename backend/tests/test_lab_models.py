"""Lab models checked against the formulas in the original papers.
MOP = Moskowitz, Ooi, Pedersen (2012, JFE 104) sec. 2.4 eq. (1) and sec. 4; Corsi (2009, JFEc) eqs. (3), (4), (6)/(8)."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core import lab_models as lm


def test_mop_delta_gives_60_day_centre_of_mass():
    d = lm.MOP_DELTA
    assert d / (1 - d) == pytest.approx(60.0)
    w = (1 - d) * d ** np.arange(20000)
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert (w * np.arange(20000)).sum() == pytest.approx(60.0, rel=1e-6)


def test_mop_vol_matches_iid_vol_and_uses_only_past_returns():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 6000))
    s = lm.mop_ex_ante_vol(r)
    assert s.iloc[-1] == pytest.approx(0.01 * np.sqrt(261), rel=0.15)
    # s_t depends on returns up to t-1 only: a shock at t leaves s_t unchanged
    r2 = r.copy(); r2.iloc[3000] = 0.5
    s2 = lm.mop_ex_ante_vol(r2)
    assert s2.iloc[3000] == pytest.approx(s.iloc[3000])
    assert s2.iloc[3001] > s.iloc[3001]


def test_mop_vol_brute_force_formula():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.02, 400)
    d = lm.MOP_DELTA
    t = 399
    past = r[:t][::-1]                       # r_{t-1-i}, i = 0..
    w = (1 - d) * d ** np.arange(len(past))
    rbar = (w * past).sum() / w.sum()
    var = 261 * (w * (past - rbar) ** 2).sum() / w.sum()
    assert lm.mop_ex_ante_vol(pd.Series(r)).iloc[t] == pytest.approx(np.sqrt(var), rel=1e-9)


def test_tsmom_sign_and_40pct_vol_scaling():
    idx = pd.bdate_range("2010-01-01", periods=800)
    rng = np.random.default_rng(2)
    up = pd.Series(100 * np.exp(np.cumsum(0.001 + rng.normal(0, 0.01, 800))), idx)
    out = lm.tsmom(up, lookback_days=252, target_vol=0.40)
    live = out.dropna(subset=["weight"])
    assert (live["weight"] > 0).all()
    np.testing.assert_allclose(live["weight"], 0.40 / live["sigma"], rtol=1e-12)
    # weights change only at month ends
    assert live["weight"].diff().fillna(0).ne(0).sum() <= live.index.to_period("M").nunique()
    down = pd.Series(up.values[::-1], idx)
    assert (lm.tsmom(down)["weight"].dropna().iloc[-100:] < 0).all()


def test_tsmom_no_lookahead():
    idx = pd.bdate_range("2010-01-01", periods=700)
    rng = np.random.default_rng(3)
    p = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 700))), idx)
    a = lm.tsmom(p)
    p2 = p.copy(); p2.iloc[600:] *= 3.0     # change the future
    b = lm.tsmom(p2)
    pd.testing.assert_series_equal(a["weight"].iloc[:600], b["weight"].iloc[:600])
    pd.testing.assert_series_equal(a["pnl"].iloc[:600], b["pnl"].iloc[:600])


def test_realized_vol_is_sqrt_sum_squares_per_day():
    idx = pd.to_datetime(["2020-01-02 10:00", "2020-01-02 10:05", "2020-01-02 10:10",
                          "2020-01-03 10:00", "2020-01-03 10:05"])
    close = pd.Series([100, 101, 100, 100, 102], idx, dtype=float)
    rv = lm.realized_vol(close)
    assert rv.iloc[0] == pytest.approx(np.sqrt(np.log(101 / 100) ** 2 + np.log(100 / 101) ** 2))
    assert rv.iloc[1] == pytest.approx(abs(np.log(102 / 100)))   # the overnight gap is not an intraday return


def test_har_recovers_known_coefficients():
    rng = np.random.default_rng(4)
    c, bd, bw, bm = 0.002, 0.35, 0.30, 0.25
    n = 20000
    rv = np.full(n, 0.01)
    for t in range(22, n - 1):
        rv[t + 1] = c + bd * rv[t] + bw * rv[t - 4:t + 1].mean() + bm * rv[t - 21:t + 1].mean() + rng.normal(0, 0.001)
    fit = lm.har_fit(pd.Series(rv))
    for k, v in dict(c=c, beta_d=bd, beta_w=bw, beta_m=bm).items():
        assert fit[k] == pytest.approx(v, abs=0.03), k
    assert fit["forecast"] > 0


def test_dsr_reproduces_bailey_lopez_de_prado_2014_numerical_example():
    """JPM 40(5) 'A numerical example': N=100, V[SR]=0.5 (annual), T=1250, skew=-3, kurt=10, SR=2.5 annual
    -> SR0 = 0.1132 (daily), DSR = 0.9004; with N=46, DSR = 0.9505."""
    import math
    from backend.app.core.metrics import deflated_sharpe, expected_max_normal
    for n, sr0_paper, dsr_paper in ((100, 0.1132, 0.9004), (46, None, 0.9505)):
        sr0 = math.sqrt(0.5 / 250) * expected_max_normal(n)
        if sr0_paper:
            assert sr0 == pytest.approx(sr0_paper, abs=1e-4)
        assert deflated_sharpe(2.5 / math.sqrt(250), [], 1250, -3, 10, sr0=sr0) == pytest.approx(dsr_paper, abs=1e-4)


def test_tsmom_futures_hits_target_vol_on_iid_points():
    idx = pd.bdate_range("2000-01-03", periods=5000)
    rng = np.random.default_rng(5)
    p = pd.Series(4000 + np.cumsum(0.3 + rng.normal(0, 20, 5000)), idx)
    out = lm.tsmom_futures(p, point_value=50, capital=1_000_000, target_vol=0.10)
    pnl = out["pnl"].dropna()
    realised = pnl.std() * np.sqrt(261) / 1_000_000
    assert realised == pytest.approx(0.10, rel=0.1)
    live = out.dropna(subset=["contracts"])
    np.testing.assert_allclose(live["contracts"].abs(), 0.10 * 1e6 / (live["sigma_points"] * 50))
    # additive back-adjustment shift leaves everything unchanged
    shifted = lm.tsmom_futures(p - 3000, point_value=50, capital=1_000_000, target_vol=0.10)
    pd.testing.assert_series_equal(out["pnl"], shifted["pnl"])


def test_psr_reproduces_bailey_lopez_de_prado_2012_example():
    """J. Risk 15(2), sec. 3: monthly SR=0.458, n=24 -> PSR(0)=0.982 under Normality; with skew -2.448,
    kurtosis 10.164 -> 0.913; with n=36 -> 0.953 (paper truncates 0.95351)."""
    from backend.app.core.metrics import deflated_sharpe
    psr = lambda n, g3, g4: deflated_sharpe(0.458, [], n, g3, g4, sr0=0.0)
    assert psr(24, 0, 3) == pytest.approx(0.982, abs=5e-4)
    assert psr(24, -2.448, 10.164) == pytest.approx(0.913, abs=5e-4)
    assert 0.953 <= psr(36, -2.448, 10.164) < 0.954


def test_pbo_cscv_definition_cases():
    """Bailey-Borwein-Lopez de Prado-Zhu (2017) CSCV: C(S, S/2) splits; w = rank/(N+1); PBO = P[logit <= 0].
    (The paper's text says S=16 gives 12,780 combinations; C(16,8) is 12,870.)"""
    from math import comb
    from backend.app.core.metrics import pbo_cscv
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1, (1600, 50))
    r = pbo_cscv(noise, s=16)
    assert r["splits"] == comb(16, 8) == 12870
    assert 0.3 < r["pbo"] < 0.7                         # pure noise: the IS winner is a coin flip OOS
    skill = noise.copy(); skill[:, 0] += 0.5             # one column truly better in every block
    assert pbo_cscv(skill, s=16)["pbo"] == 0.0


def test_min_variance_hedge_ratio_and_ederington_identity():
    rng = np.random.default_rng(8)
    f = rng.normal(0, 1, 5000)
    s = 0.7 * f + rng.normal(0, 0.5, 5000)
    r = lm.min_variance_hedge(s, f)
    assert r["h"] == pytest.approx(np.polyfit(f, s, 1)[0], rel=1e-12)       # OLS slope
    assert r["he"] == pytest.approx(r["rho"] ** 2, rel=1e-12)               # HE = rho^2 at h*
    for dh in (-0.1, 0.1):                                                   # h* is the minimum
        assert np.var(s - (r["h"] + dh) * f) > np.var(s - r["h"] * f)


def _sim_rg(n, w, b, g, xi, phi, t1, t2, su, seed):
    rng = np.random.default_rng(seed)
    lh = np.empty(n); lx = np.empty(n); r = np.empty(n)
    pi = b + phi * g
    lh[0] = (w + g * xi) / (1 - pi)
    for t in range(n):
        if t:
            lh[t] = w + b * lh[t - 1] + g * lx[t - 1]
        z = rng.standard_normal()
        r[t] = np.exp(lh[t] / 2) * z
        lx[t] = xi + phi * lh[t] + t1 * z + t2 * (z * z - 1) + rng.normal(0, su)
    return r, np.exp(lx)


def test_realized_garch_loglinear_recovers_parameters():
    """Hansen, Huang, Shek (2012) eqs. (4)-(5), RG(1,1), Gaussian QMLE. True values near the paper's SPY estimates."""
    true = dict(omega=0.06, beta=0.55, gamma=0.41, xi=-0.18, phi=1.04, tau1=-0.07, tau2=0.07, sigma_u=0.38)
    r, x = _sim_rg(6000, *true.values(), seed=11)
    fit = lm.fit_realized_garch(r, x)
    for k in ("beta", "gamma", "phi", "tau1", "tau2", "sigma_u"):
        assert fit[k] == pytest.approx(true[k], abs=0.05), k
    assert fit["persistence"] == pytest.approx(true["beta"] + true["phi"] * true["gamma"], abs=0.02)
    # the joint loglik splits into l(r) + l(x|r) as in HHS sec. 5.2
    assert fit["loglik"] == pytest.approx(fit["loglik_r"] + fit["loglik_x_given_r"], rel=1e-12)
    assert fit["forecast_h"] > 0


def test_realized_garch_unit_invariance():
    """Rescaling returns by k (x by k^2) leaves beta, gamma, phi, tau, sigma_u unchanged; h scales by k^2."""
    r, x = _sim_rg(3000, 0.06, 0.55, 0.41, -0.18, 1.04, -0.07, 0.07, 0.38, seed=12)
    a = lm.fit_realized_garch(r, x)
    b = lm.fit_realized_garch(100 * r, 1e4 * x)
    for k in ("beta", "gamma", "phi", "tau1", "tau2", "sigma_u"):
        assert b[k] == pytest.approx(a[k], abs=1e-3), k
    assert b["forecast_h"] == pytest.approx(1e4 * a["forecast_h"], rel=1e-3)
    assert b["loglik_r"] == pytest.approx(a["loglik_r"] - 3000 * np.log(100), abs=0.5)
