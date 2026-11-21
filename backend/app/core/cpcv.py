"""Combinatorial Purged Cross-Validation (Lopez de Prado 2018, Advances in Financial Machine Learning, ch. 12).

The T periods are cut into N contiguous groups. Every one of the C(N, k) ways of holding out k groups is a split:
the configuration with the best Sharpe on the training periods is chosen and its P&L on the k test groups recorded.
Training periods are
- purged: the `purge` periods right before each test group are dropped (a position opened there would carry its
  outcome into the test group: label overlap), and
- embargoed: the `embargo` periods right after each test group are dropped (serial correlation leaks the test
  outcome into what follows).
Each group is a test group in C(N - 1, k - 1) splits, so the test results assemble into phi = C(N - 1, k - 1) full
backtest paths (each period covered once per path). Their Sharpe ratios are a distribution of out-of-sample
performance of the whole selection procedure, where walk-forward gives one path.

pnl: T x M daily P&L of M configurations (the grid). Everything here is array arithmetic on that matrix: the
strategies are causal, so a configuration's P&L on any day does not depend on which days were used for selection.
"""
import math
from itertools import combinations
from typing import Any, Dict, List, Sequence

import numpy as np


def split_groups(t: int, n_groups: int) -> List[np.ndarray]:
    return np.array_split(np.arange(t), n_groups)


def train_mask(t: int, groups: List[np.ndarray], test: Sequence[int], purge: int, embargo: int) -> np.ndarray:
    mask = np.ones(t, bool)
    for g in test:
        lo, hi = int(groups[g][0]), int(groups[g][-1]) + 1
        mask[max(0, lo - purge):min(t, hi + embargo)] = False
    return mask


def _sharpe(x: np.ndarray, axis=0) -> np.ndarray:
    sd = x.std(axis=axis)
    return np.where(sd > 0, x.mean(axis=axis) / np.where(sd > 0, sd, 1.0), 0.0)


def cpcv(pnl: np.ndarray, n_groups: int = 6, k_test: int = 2, purge: int = 1, embargo: int = None,
         dpy: float = 252.0, select=None) -> Dict[str, Any]:
    """select: optional rule mask -> chosen column (it may look only at the training rows `mask`); default = the
    best training Sharpe."""
    pnl = np.asarray(pnl, dtype=float)
    t, m = pnl.shape
    if not 1 <= k_test < n_groups or t < 2 * n_groups:
        raise ValueError("CPCV needs 1 <= k_test < n_groups and at least 2 periods per group")
    if embargo is None:
        embargo = int(math.ceil(0.01 * t))  # AFML's suggestion: about 1% of the sample
    groups = split_groups(t, n_groups)
    splits = list(combinations(range(n_groups), k_test))
    n_paths = math.comb(n_groups - 1, k_test - 1)
    seen = [0] * n_groups                        # how many paths each group has been assigned to so far
    paths = np.zeros((n_paths, t))
    chosen = []
    for test in splits:
        mask = train_mask(t, groups, test, purge, embargo)
        if not mask.any():
            raise ValueError(f"CPCV: test groups {test} leave no training periods after purge and embargo; "
                             "use fewer test groups or a smaller purge/embargo")
        best = int(select(mask)) if select is not None else int(np.argmax(_sharpe(pnl[mask])))
        chosen.append(best)
        for g in test:
            paths[seen[g], groups[g]] = pnl[groups[g], best]
            seen[g] += 1
    srs = _sharpe(paths, axis=1) * math.sqrt(dpy)
    share = {}
    for c in chosen:
        share[c] = share.get(c, 0) + 1 / len(chosen)
    return {"groups": n_groups, "k_test": k_test, "splits": len(splits), "paths": n_paths, "purge": purge,
            "embargo": embargo, "path_sharpes": [round(float(s), 4) for s in srs],
            "median_sharpe": round(float(np.median(srs)), 4),
            "p5_sharpe": round(float(np.percentile(srs, 5)), 4) if len(srs) > 1 else round(float(srs[0]), 4),
            "share_positive": round(float(np.mean(srs > 0)), 4), "chosen_share": share,
            "path_series": paths.tolist() if t * n_paths <= 200_000 else None,
            "path_net": [round(float(p.sum()), 2) for p in paths]}
