"""Numba fast-forward over quiet bars for StrategyEngine.

A bar is quiet when nothing can trade on it: no blackout, no explicit fill, the signal asks for the position
already held (or the post-stop lock holds), and no stop / target / trailing level can be touched along the
bar's price path. On such bars the engine only updates MAE/MFE water marks and the bar's equity, close /
worst / best mark-to-market. This kernel does exactly that, with the same operations in the same order as the
Python loop, and returns at the first bar that is not quiet, which Python then processes as before.

Exactness rules followed here:
- Python's max(a, b) returns a unless b > a, min(a, b) returns a unless b < a: written out explicitly.
- Sums start from 0 and add lots in list order: the same rounding as the Python sum.
- The trailing level involves round(x, 10), which numba does not reproduce bit for bit. The kernel only needs
  to know that the level is NOT touched: it uses the level before that final round (they differ by < 1e-10)
  and hands every bar within TRAIL_MARGIN of it back to Python, which computes the exact level.
- No fastmath: IEEE operations, no reassociation or fused multiply-add.
"""
import os

import numpy as np

try:
    from numba import njit
except ImportError:  # pure-Python engine is used instead
    njit = None

TRAIL_MARGIN = 1e-8


def _fast_forward(i, n, fills_mode, on_close, tgt, o, h, l, c, blackout, fill_bar,
                  side, qty, entry, hw, lw, fixed, has_fixed, target, has_target,
                  cur, lock_active, lock_val, realized, pv, tr, tick, no_exits, use_path, prices, offsets,
                  equity, eq_low, eq_high):
    """Process quiet bars from i. Returns (first bar Python must process, first ruined bar or -1,
    last order target seen or 0, whether one was seen). hw / lw are updated in place."""
    nl = side.shape[0]
    ruined = -1
    last_d = 0
    have_d = False
    path = np.empty(4)
    new_hw = np.empty(nl)
    new_lw = np.empty(nl)
    while i < n:
        if blackout[i]:
            break
        d_seen = False
        d_val = 0
        if fills_mode:
            if fill_bar[i]:
                break
        else:
            # orders: next-bar-open rebalance (i > 0) or the close rebalance; quiet only if they change nothing
            if on_close:
                d_val = tgt[i]
                d_seen = True
            elif i > 0:
                d_val = tgt[i - 1]
                d_seen = True
            if d_seen:
                if lock_active:
                    if d_val != lock_val:
                        break
                elif d_val != cur:
                    break
        # water marks, tentatively (committed only if the whole bar is quiet)
        touched = False
        for k in range(nl):
            a_hw = hw[k]
            a_lw = lw[k]
            if fills_mode or no_exits:
                if h[i] > a_hw:
                    a_hw = h[i]
                if l[i] < a_lw:
                    a_lw = l[i]
            else:
                s = side[k]
                if use_path and offsets[i + 1] > offsets[i]:
                    p = prices[offsets[i]:offsets[i + 1]]
                else:
                    if (h[i] - o[i]) <= (o[i] - l[i]):
                        path[0] = o[i]; path[1] = h[i]; path[2] = l[i]; path[3] = c[i]
                    else:
                        path[0] = o[i]; path[1] = l[i]; path[2] = h[i]; path[3] = c[i]
                    p = path
                for j in range(p.shape[0]):
                    b = p[j]
                    if tr != 0.0:
                        water = a_hw if s > 0 else a_lw
                        x = water * (1 - s * tr)
                        t = np.rint(x / tick) * tick if tick > 0 else x
                        if s * (b - t) <= TRAIL_MARGIN:
                            touched = True
                            break
                    if has_fixed[k] and s * (b - fixed[k]) <= 0:
                        touched = True
                        break
                    if has_target[k] and s * (b - target[k]) >= 0:
                        touched = True
                        break
                    if b > a_hw:
                        a_hw = b
                    if b < a_lw:
                        a_lw = b
                if touched:
                    break
                if h[i] > a_hw:
                    a_hw = h[i]
                if l[i] < a_lw:
                    a_lw = l[i]
            new_hw[k] = a_hw
            new_lw[k] = a_lw
        if touched:
            break
        # the bar is quiet: commit
        for k in range(nl):
            hw[k] = new_hw[k]
            lw[k] = new_lw[k]
        if d_seen:
            last_d = d_val
            have_d = True
        if nl == 0:
            equity[i] = realized
            eq_low[i] = realized
            eq_high[i] = realized
            if realized <= 0 and ruined < 0:
                ruined = i
        else:
            u_close = 0.0
            u_low = 0.0
            u_high = 0.0
            for k in range(nl):
                q = side[k] * qty[k]
                u_close += q * (c[i] - entry[k]) * pv
                if side[k] > 0:
                    worst = l[i]
                    best = h[i]
                else:
                    worst = h[i]
                    best = l[i]
                u_low += q * (worst - entry[k]) * pv
                u_high += q * (best - entry[k]) * pv
            e = realized + u_close
            equity[i] = e
            if e <= 0 and ruined < 0:
                ruined = i
            lo = realized + u_low
            eq_low[i] = lo if lo < e else e
            hi = realized + u_high
            eq_high[i] = hi if hi > e else e
        i += 1
    return i, ruined, last_d, have_d


# BF_NO_FASTPATH=1 forces the pure-Python engine (for cross-checks)
fast_forward = njit(cache=True, nogil=True)(_fast_forward) if njit and not os.environ.get("BF_NO_FASTPATH") else None
