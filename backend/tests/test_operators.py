"""BRAIN-style time-series operators: each checked against a plain loop and for causality."""
import numpy as np
import pandas as pd
import pytest

from backend.app.core import operators as op

rng = np.random.default_rng(7)
X = pd.Series(np.cumsum(rng.normal(0, 1, 300)) + 100)
X[[20, 21, 150]] = np.nan
Y = pd.Series(rng.normal(0, 1, 300))
D = 10


def _loop(fn, x, d):
    """Oracle: apply fn to each trailing window of exactly d bars (NaN until d bars exist)."""
    out = np.full(len(x), np.nan)
    for t in range(d - 1, len(x)):
        out[t] = fn(np.asarray(x[t - d + 1:t + 1], dtype=float))
    return out


def _nanfn(f):
    def g(w):
        v = w[~np.isnan(w)]
        return f(v) if len(v) else np.nan
    return g


ORACLES = {
    "ts_mean": _nanfn(np.mean),
    "ts_sum": _nanfn(np.sum),
    "ts_std_dev": _nanfn(lambda v: np.std(v, ddof=0)),
    "ts_product": _nanfn(np.prod),
    "ts_count_nans": lambda w: float(np.isnan(w).sum()),
    "ts_decay_linear": lambda w: np.nansum(w * np.arange(1, len(w) + 1)) / np.arange(1, len(w) + 1)[~np.isnan(w)].sum(),
    "ts_arg_max": lambda w: float(len(w) - 1 - np.nanargmax(w)),
    "ts_arg_min": lambda w: float(len(w) - 1 - np.nanargmin(w)),
    "ts_scale": lambda w: (w[-1] - np.nanmin(w)) / (np.nanmax(w) - np.nanmin(w)),
    "ts_rank": lambda w: np.nan if np.isnan(w[-1]) else
        ((w[~np.isnan(w)] < w[-1]).sum() + 0.5 * ((w[~np.isnan(w)] == w[-1]).sum() - 1)) / (np.isfinite(w).sum() - 1),
    "ts_zscore": lambda w: (w[-1] - np.nanmean(w)) / np.nanstd(w),
    "ts_av_diff": lambda w: w[-1] - np.nanmean(w),
}


@pytest.mark.parametrize("name", sorted(ORACLES))
def test_matches_loop_oracle(name):
    got = getattr(op, name)(X, D).to_numpy()
    want = _loop(ORACLES[name], X, D)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_delay_delta_corr_cov():
    np.testing.assert_allclose(op.ts_delay(X, 3), X.shift(3), equal_nan=True)
    np.testing.assert_allclose(op.ts_delta(X, 3), X - X.shift(3), equal_nan=True)
    corr = _loop(lambda w: np.nan, X, D)
    for t in range(D - 1, len(X)):
        a, b = X[t - D + 1:t + 1].to_numpy(), Y[t - D + 1:t + 1].to_numpy()
        m = ~np.isnan(a)
        corr[t] = np.corrcoef(a[m], b[m])[0, 1]
    np.testing.assert_allclose(op.ts_corr(X, Y, D), corr, rtol=1e-9, equal_nan=True)


ALL = ["ts_mean", "ts_sum", "ts_std_dev", "ts_product", "ts_count_nans", "ts_decay_linear", "ts_arg_max",
       "ts_arg_min", "ts_scale", "ts_rank", "ts_zscore", "ts_av_diff", "ts_delay", "ts_delta", "ts_backfill",
       "days_from_last_change"]


@pytest.mark.parametrize("name", ALL)
def test_causal_value_at_t_ignores_the_future(name):
    f = (lambda x, d: op.days_from_last_change(x)) if name == "days_from_last_change" else getattr(op, name)
    full = f(X, D).to_numpy()
    for k in (60, 151, 250):
        part = f(X[:k], D).to_numpy()
        np.testing.assert_allclose(part, full[:k], equal_nan=True, err_msg=name)


def test_trade_when_holds_until_exit():
    entry = pd.Series([0, 1, 0, 0, 0, 1, 0, 0])
    value = pd.Series([5, 6, 7, 8, 9, 10, 11, 12], dtype=float)
    exit_ = pd.Series([0, 0, 0, 1, 0, 0, 0, 0])
    got = op.trade_when(entry, value, exit_).to_numpy()
    np.testing.assert_array_equal(got, [np.nan, 6, 6, np.nan, np.nan, 10, 10, 10])


def test_hump_ignores_small_changes():
    got = op.hump(pd.Series([1.0, 1.005, 1.2, 1.21, 0.5]), hump=0.05).to_numpy()
    np.testing.assert_allclose(got, [1.0, 1.0, 1.2, 1.2, 0.5])


def test_backfill_and_days_since_change():
    s = pd.Series([1.0, np.nan, np.nan, np.nan, 2.0, 2.0, 3.0])
    np.testing.assert_allclose(op.ts_backfill(s, 2), [1, 1, 1, np.nan, 2, 2, 3], equal_nan=True)
    np.testing.assert_allclose(op.days_from_last_change(pd.Series([1, 1, 2, 2, 2, 3.0])), [0, 1, 0, 1, 2, 0])
    np.testing.assert_allclose(op.signed_power(pd.Series([-4.0, 9.0]), 0.5), [-2, 3])


def test_arg_max_ties_count_from_the_latest_bar():
    np.testing.assert_allclose(op.ts_arg_max(pd.Series([3.0, 1, 3, 2, 3]), 3), [np.nan, np.nan, 0, 1, 0], equal_nan=True)


def test_trade_when_accepts_scalars():
    got = op.trade_when(pd.Series([0, 1, 0, 0]), 1.0, pd.Series([0, 0, 0, 1])).to_numpy()
    np.testing.assert_array_equal(got, [np.nan, 1, 1, np.nan])
