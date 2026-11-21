"""Combinatorial purged cross-validation (Lopez de Prado 2018, AFML ch. 12)."""
from math import comb

import numpy as np
import pytest

from backend.app.core import cpcv as C


def test_train_mask_purges_and_embargoes():
    groups = C.split_groups(100, 5)  # 5 groups of 20
    mask = C.train_mask(100, groups, test=(1,), purge=3, embargo=2)
    assert not mask[20:40].any()          # test group 1
    assert not mask[17:20].any()          # purge: 3 days before the test group
    assert not mask[40:42].any()          # embargo: 2 days after
    assert mask[:17].all() and mask[42:].all()


def test_path_count_and_coverage():
    rng = np.random.default_rng(0)
    pnl = rng.standard_normal((600, 8))
    out = C.cpcv(pnl, n_groups=6, k_test=2, purge=1, embargo=1)
    assert out["splits"] == comb(6, 2) and out["paths"] == comb(5, 1)
    for p in out["path_series"]:
        assert len(p) == 600  # every path covers every period exactly once


def test_no_leak_on_noise():
    rng = np.random.default_rng(1)
    srs = []
    for _ in range(30):
        pnl = rng.standard_normal((750, 40)) * 0.01
        srs.extend(C.cpcv(pnl, n_groups=6, k_test=2, dpy=252)["path_sharpes"])
    assert abs(np.mean(srs)) < 0.15  # annualised; the in-sample best would sit near +2


def test_real_edge_is_found_and_kept():
    rng = np.random.default_rng(2)
    pnl = rng.standard_normal((1000, 20)) * 0.01
    pnl[:, 7] += 0.002  # annual Sharpe ~3
    out = C.cpcv(pnl, n_groups=8, k_test=2, dpy=252)
    assert out["chosen_share"].get(7, 0) > 0.9
    assert np.median(out["path_sharpes"]) > 1.5 and out["share_positive"] == 1.0


def test_grid_reports_discovery_stats():
    from backend.app.core.optimizer import optimize
    from backend.app.core.strategy_engine import StrategySettings
    from backend.app.core.templates import SMA_CROSS
    ranges = {"fast_period": {"start": 10, "stop": 30, "step": 10}, "slow_period": {"start": 40, "stop": 80, "step": 20}}
    g = optimize(("BTC_USDT_1h.csv", "raw", None, None), SMA_CROSS, StrategySettings(), ranges, min_trades=1, workers=1)
    d = g["discovery"]
    assert d["tested"] == 9 and d["holm_significant"] <= d["raw_significant"]
    assert d["by_significant"] <= d["bh_significant"] <= d["raw_significant"]
    assert d["cpcv"]["paths"] == 5 and len(d["cpcv"]["path_sharpes"]) == 5
    assert d["stepm"]["survivors"] >= 0
