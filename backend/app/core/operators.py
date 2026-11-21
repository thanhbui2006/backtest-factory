"""WorldQuant BRAIN-style time-series operators for strategy code (single instrument).

Every operator is causal: the value at bar t uses bars t-d+1 .. t only, and is NaN until d bars exist.
`d` counts bars of the chosen timeframe (BRAIN counts days). NaNs inside a window are ignored.
Cross-sectional / group / vector operators need many instruments at once and are not included.
"""
import numpy as np
import pandas as pd


def _s(x) -> pd.Series:
    return x.astype(float) if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float))


def _warm(out: pd.Series, d: int) -> pd.Series:
    out.iloc[:d - 1] = np.nan  # fewer than d bars seen yet
    return out


def _blocks(x, d, fn):
    """Apply a vectorized fn(windows[k, d]) -> values[k] over all trailing windows, in memory-bounded blocks.
    Windows before bar d-1 are left-padded with NaN."""
    s = _s(x)
    d = int(d)
    v = np.concatenate((np.full(d - 1, np.nan), s.to_numpy()))
    out = np.empty(len(s))
    step = max(1, 4_000_000 // d)
    for a in range(0, len(s), step):
        b = min(len(s), a + step)
        out[a:b] = fn(np.lib.stride_tricks.sliding_window_view(v[a:b + d - 1], d))
    return _warm(pd.Series(out, index=s.index), d)


def _bars_since(w, pick):
    """Bars since the window max/min; ties take the most recent bar, so today's extreme is always 0."""
    ok = np.isfinite(w).any(axis=1)
    rev = np.where(np.isnan(w), -np.inf if pick is np.argmax else np.inf, w)[:, ::-1]
    return np.where(ok, pick(rev, axis=1), np.nan)


def _roll(x, d):
    return _s(x).rolling(int(d), min_periods=1)


def ts_mean(x, d):
    return _warm(_roll(x, d).mean(), d)


def ts_sum(x, d):
    return _warm(_roll(x, d).sum(), d).where(ts_count_nans(x, d) < d)


def ts_std_dev(x, d):
    return _warm(_roll(x, d).std(ddof=0), d)


def ts_zscore(x, d):
    return (_s(x) - ts_mean(x, d)) / ts_std_dev(x, d)


def ts_av_diff(x, d):
    return _s(x) - ts_mean(x, d)


def ts_delay(x, d):
    return _s(x).shift(int(d))


def ts_delta(x, d):
    return _s(x) - _s(x).shift(int(d))


def ts_count_nans(x, d):
    return _warm(_s(x).isna().astype(float).rolling(int(d), min_periods=1).sum(), d)


def ts_product(x, d):
    return _warm(_roll(x, d).apply(lambda w: np.prod(w[~np.isnan(w)]) if np.isfinite(w).any() else np.nan,
                                   raw=True), d)


def ts_decay_linear(x, d):
    """Weighted mean with weights 1..d (newest bar weighs d); NaN bars drop out of the weights."""
    s = _s(x)
    v = s.to_numpy()
    ok = ~np.isnan(v)
    w = np.arange(int(d), 0, -1, dtype=float)  # convolution flips: w[0] multiplies the newest bar
    num = np.convolve(np.where(ok, v, 0.0), w)[:len(v)]
    den = np.convolve(ok.astype(float), w)[:len(v)]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.Series(np.where(den > 0, num / den, np.nan), index=s.index)
    return _warm(out, d)


def ts_arg_max(x, d):
    """Bars since the window maximum (0 = today; ties take the most recent)."""
    return _blocks(x, d, lambda w: _bars_since(w, np.argmax))


def ts_arg_min(x, d):
    return _blocks(x, d, lambda w: _bars_since(w, np.argmin))


def ts_scale(x, d, constant=0.0):
    lo, hi = _roll(x, d).min(), _roll(x, d).max()
    return _warm((_s(x) - lo) / (hi - lo), d) + constant


def ts_rank(x, d, constant=0.0):
    """Rank of today's value inside the window, 0 (lowest) .. 1 (highest); ties take the average rank."""
    def rank(w):
        last = w[:, -1:]
        n = np.isfinite(w).sum(axis=1)
        less = (w < last).sum(axis=1)
        ties = (w == last).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (less + 0.5 * (ties - 1)) / (n - 1)
        return np.where(np.isnan(last[:, 0]) | (n < 2), np.nan, r)
    return _blocks(x, d, rank) + constant


def ts_corr(x, y, d):
    return _warm(_s(x).rolling(int(d), min_periods=2).corr(_s(y)), d)


def ts_covariance(y, x, d):
    return _warm(_s(y).rolling(int(d), min_periods=2).cov(_s(x)), d)


def ts_backfill(x, d):
    """Carry the last valid value forward for at most d bars."""
    return _s(x).ffill(limit=int(d))


def days_from_last_change(x):
    s = _s(x)
    changed = s.ne(s.shift()).to_numpy()
    out = np.zeros(len(s))
    for i in range(1, len(s)):
        out[i] = 0.0 if changed[i] else out[i - 1] + 1
    return pd.Series(out, index=s.index)


def hump(x, hump=0.01):
    """Only follow x when it moves more than `hump` away from the last kept value (cuts turnover)."""
    v = _s(x).to_numpy()
    out = v.copy()
    for i in range(1, len(v)):
        prev = out[i - 1]
        out[i] = v[i] if np.isnan(prev) or not abs(v[i] - prev) <= hump else prev
    return pd.Series(out, index=_s(x).index)


def trade_when(x, y, z):
    """Exit (NaN = flat) when z > 0; else take y when x > 0; else hold the previous value.
    Any argument may be a scalar (e.g. trade_when(cond, 1, exit_cond))."""
    ref = next((a for a in (x, y, z) if np.ndim(a)), None)
    index = ref.index if isinstance(ref, pd.Series) else pd.RangeIndex(len(ref))
    xs, ys, zs = (np.broadcast_to(np.asarray(a, dtype=float), (len(index),)) for a in (x, y, z))
    out = np.full(len(index), np.nan)
    prev = np.nan
    for i in range(len(index)):
        prev = np.nan if zs[i] > 0 else ys[i] if xs[i] > 0 else prev
        out[i] = prev
    return pd.Series(out, index=index)


def signed_power(x, y):
    v = _s(x)
    return np.sign(v) * np.abs(v) ** y


def if_else(cond, a, b):
    c = _s(cond)
    return pd.Series(np.where(c.to_numpy() > 0, a, b), index=c.index)


OPERATORS = {name: fn for name, fn in globals().items()
             if callable(fn) and not name.startswith("_") and fn.__module__ == __name__}
