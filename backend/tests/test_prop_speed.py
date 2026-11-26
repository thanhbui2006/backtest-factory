import time

import numpy as np

from backend.app.core.prop_firm import PropRules, compress_days, prop_firm_monte_carlo, simulate_account


def _days(n=80, steps=1380, active=0.15, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        on = rng.random(steps) < active
        p = np.where(on, rng.normal(0, 40, steps), 0.0)
        out.append([(float(a), float(min(a, 0) - abs(b) * o), float(max(a, 0) + abs(c) * o))
                    for a, b, c, o in zip(p, rng.normal(0, 20, steps), rng.normal(0, 20, steps), on)])
    return out


def test_compression_is_exact_for_every_rule_set():
    days = _days()
    for kind in ("eod", "intraday", "static"):
        for dll in (None, 800.0):
            r = PropRules(drawdown_type=kind, daily_loss_limit=dll, consistency_pct=50, trail_stop_offset=100)
            assert simulate_account(compress_days(days), r) == simulate_account(days, r)


def test_one_minute_scan_finishes_fast():
    days = _days(n=200)
    t = time.time()
    prop_firm_monte_carlo(days, PropRules(), contracts=(0.5, 1.0, 2.0), n_sims=300)
    assert time.time() - t < 20


def test_numba_kernel_matches_python_exactly():
    from backend.app.core.prop_firm import _flat, _sim_fast
    days = _days(n=60, steps=300, active=0.5, seed=4)
    rng = np.random.default_rng(1)
    for kind in ("eod", "intraday", "static"):
        for dll, fails in ((None, False), (500.0, False), (500.0, True)):
            for cons in (None, 40):
                r = PropRules(
                    drawdown_type=kind, daily_loss_limit=dll, dll_fails=fails, consistency_pct=cons,
                    trail_stop_offset=100, min_days=2, max_drawdown=1500, profit_target=2000)
                for size in (0.5, 2.0):
                    flat = _flat(days, size)
                    scaled = [[tuple(x * size for x in st) for st in d] for d in days]
                    for _ in range(20):
                        path = rng.integers(0, len(days), 60)
                        a = simulate_account([scaled[i] for i in path], r)
                        b = _sim_fast(flat, path, r)
                        assert a["result"] == b["result"] and a["days"] == b["days"] and abs(a["balance"] - b["balance"]) < 1e-6
