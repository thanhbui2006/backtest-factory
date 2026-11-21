"""The eight classic ML methods applied to the Analytics tab (daily returns) and to Monte Carlo paths.
Design note: reports/Học máy cho Analytics và Monte Carlo.md.

ANALYTICS (strategy daily return r_t, benchmark = the traded instrument, b_t its daily return):
  Linear regression   CAPM-style attribution r_t = a + beta b_t + e (Newey-West t, 5 lags) and Treynor-Mazuy (1966)
                      market timing r_t = a + beta b_t + gamma b_t^2 + e: gamma > 0 = the strategy is long convexity.
  Logistic, tree, random forest, k-NN, SVM
                      does the market state known at the close of day t-1 tell whether the strategy gains on day t?
                      Chronological 70/30 split, AUC + Mann-Whitney p + Holm over the five.
  k-means             market regimes on (20-day benchmark move / sigma, volatility ratio 20/120); the strategy's Sharpe in
                      each regime on the first 70% and on the last 30% (stable or not).
  PCA                 a 2-D map of the market-state features; each day a dot coloured by the strategy's return.
  k-NN analog         the 50 past days whose state is closest to the last day's: their next-day strategy returns
                      (mean and 90% interval) = "what usually happened next in conditions like now".
Features at t (all from bars <= t-1 relative to the return they explain): b_{t-1}/sigma, 5- and 20-day benchmark moves
over sigma, vol ratio 20/120, weekday of t.

MONTE CARLO (simulated equity paths, one row per simulation, one column per trade):
  "Bad" path = its maximum drawdown is in the worst 20% of the simulations (always balanced, unlike ruin).
  Early features at a checkpoint (25% of the trades): return so far, drawdown from peak so far, max drawdown so far,
  win rate so far, longest losing streak so far.
  Logistic, tree (depth 2 = an early-warning rule), random forest, k-NN, SVM: train on half the simulations, AUC on the
  other half -> how early a bad path can be recognised (for a live stop-trading rule).
  Linear regression   final max drawdown on the early features (R^2: how much the start tells about the worst case).
  k-means             4 path archetypes on the normalised path shape (50 points); medoid path, share, median outcome.
  PCA                 principal shapes of the paths (PC1 usually = final level, PC2 = when the drawdown comes) and
                      where the real backtest path sits (percentile of its score)."""
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app.core.result_ml import CLASSIFIERS, CNAME, _model, ols_hc1

A_FEAT = ["b_lag", "b5", "b20", "vol_ratio", "weekday"]
A_LABEL = {"b_lag": "Thị trường hôm qua (σ)", "b5": "Thị trường 5 ngày (σ)", "b20": "Thị trường 20 ngày (σ)",
           "vol_ratio": "Vol 20/120 ngày", "weekday": "Thứ (0 = T2)"}
M_FEAT = ["ret_so_far", "dd_now", "maxdd_so_far", "win_rate", "lose_streak"]
M_LABEL = {"ret_so_far": "Lợi nhuận tới mốc (%)", "dd_now": "Đang sụt từ đỉnh (%)", "maxdd_so_far": "Sụt sâu nhất tới mốc (%)",
           "win_rate": "Tỉ lệ lệnh thắng tới mốc", "lose_streak": "Chuỗi thua dài nhất tới mốc"}


def _classify(Xtr, ytr, Xte, yte, seed=0) -> List[Dict[str, Any]]:
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    from backend.app.core.multitest import holm
    out = []
    for m in CLASSIFIERS:
        mdl = _model(m, len(Xtr), seed).fit(Xtr, ytr)
        s = mdl.decision_function(Xte) if m == "svm" else mdl.predict_proba(Xte)[:, 1]
        out.append({"model": m, "name": CNAME[m], "auc": float(roc_auc_score(yte, s)),
                    "auc_p": float(mannwhitneyu(s[yte == 1], s[yte == 0], alternative="greater").pvalue), "_m": mdl})
    for o, a in zip(out, holm([o["auc_p"] for o in out])):
        o["auc_p_holm"] = a
    return out


def nw_ols(y, X, lags=5):
    X1 = np.c_[np.ones(len(X)), X]
    XtXi = np.linalg.pinv(X1.T @ X1)
    b = XtXi @ X1.T @ y
    e = y - X1 @ b
    u = X1 * e[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.maximum(np.diag(V), 1e-300))
    return {"b": b, "t": b / se, "r2": float(1 - e.var() / y.var()) if y.var() > 0 else 0.0}


def analytics_ml(days, equity, bench_close, seed: int = 0, train_frac: float = 0.7) -> Optional[Dict[str, Any]]:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.inspection import permutation_importance
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import export_text
    eq = np.asarray(equity, float)
    bc = pd.Series(np.asarray(bench_close, float)).ffill().bfill().to_numpy()
    if len(eq) < 300:
        return {"error": f"cần ít nhất 300 ngày giao dịch cho phần học máy (đang có {len(eq)}); chọn khoảng ngày dài hơn"}
    if not np.all(eq > 0):
        return {"error": "vốn chạm 0, lợi nhuận ngày không xác định"}
    idx = pd.to_datetime([str(int(d)) for d in days], format="%Y%m%d")
    r = np.r_[np.nan, eq[1:] / eq[:-1] - 1]
    db = np.r_[np.nan, np.diff(bc)]
    b = db / (np.r_[np.nan, bc[:-1]] if bc.min() > 0 else np.nanmean(np.abs(bc)))   # back-adjusted: per mean level
    sig = pd.Series(db).rolling(20).std().shift(1).to_numpy()
    cs = np.cumsum(np.nan_to_num(db))
    f = pd.DataFrame({"r": r, "b": b, "b_lag": np.r_[np.nan, db[:-1]] / sig,
                      "b5": (np.r_[np.full(1, np.nan), cs[:-1]] - np.r_[np.full(6, np.nan), cs[:-6]]) / (sig * math.sqrt(5)),
                      "b20": (np.r_[np.full(1, np.nan), cs[:-1]] - np.r_[np.full(21, np.nan), cs[:-21]]) / (sig * math.sqrt(20)),
                      "vol_ratio": (pd.Series(db).rolling(20).std() / pd.Series(db).rolling(120).std()).shift(1).to_numpy(),
                      "weekday": idx.weekday}, index=idx)
    f = f[np.isfinite(f).all(axis=1)]
    n = len(f)
    if n < 250:
        return {"error": f"sau khi bỏ 120 ngày đầu để tính biến còn {n} ngày, cần ≥ 250"}
    y, x = f["r"].to_numpy(), f["b"].to_numpy()
    capm, tm = nw_ols(y, x[:, None]), nw_ols(y, np.c_[x, x ** 2])
    cut = int(n * train_frac)
    X = f[A_FEAT].to_numpy()
    up = (y > 0).astype(int)
    out: Dict[str, Any] = {"n_days": n, "n_train": cut, "labels": A_LABEL, "features": A_FEAT,
                           "attribution": {"alpha_ann": float(capm["b"][0] * 252), "alpha_t": float(capm["t"][0]),
                                           "beta": float(capm["b"][1]), "beta_t": float(capm["t"][1]), "r2": capm["r2"],
                                           "timing_gamma": float(tm["b"][2]), "timing_t": float(tm["t"][2])}}
    # classify only days with a position (r != 0): flat days are predictable from the market (a crossover follows a
    # move) and would let a model "win" by spotting flat days instead of gaining days
    inv = y != 0
    tr_m, te_m = inv & (np.arange(n) < cut), inv & (np.arange(n) >= cut)
    out["flat_share"] = float(1 - inv.mean())
    if len(set(up[tr_m])) == 2 and len(set(up[te_m])) == 2 and tr_m.sum() >= 100 and te_m.sum() >= 50:
        cl = _classify(X[tr_m], up[tr_m], X[te_m], up[te_m], seed)
        rf = next(c["_m"] for c in cl if c["model"] == "forest")
        pi = permutation_importance(rf, X[te_m], up[te_m], n_repeats=20, random_state=seed, scoring="roc_auc")
        out["classifiers"] = [{k: v for k, v in c.items() if k != "_m"} for c in cl]
        out["base_up_test"] = float(up[te_m].mean())
        out["n_test_invested"] = int(te_m.sum())
        out["importance"] = sorted([{"feature": a, "mean": float(m), "std": float(s)} for a, m, s in
                                    zip(A_FEAT, pi.importances_mean, pi.importances_std)], key=lambda q: -q["mean"])
        out["tree_rules"] = export_text(next(c["_m"] for c in cl if c["model"] == "tree"), feature_names=A_FEAT, show_weights=True)
    # regimes
    km = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=seed)).fit(f[["b20", "vol_ratio"]].to_numpy()[:cut])
    lab = km.predict(f[["b20", "vol_ratio"]].to_numpy())
    cent = km.steps[0][1].inverse_transform(km.steps[1][1].cluster_centers_)
    sh = lambda v: float(v.mean() / v.std(ddof=1) * math.sqrt(252)) if len(v) > 10 and v.std() > 0 else None
    out["regimes"] = [{"k": k, "b20": float(cent[k][0]), "vol_ratio": float(cent[k][1]),
                       "train_days": int((lab[:cut] == k).sum()), "train_sharpe": sh(y[:cut][lab[:cut] == k]),
                       "test_days": int((lab[cut:] == k).sum()), "test_sharpe": sh(y[cut:][lab[cut:] == k])} for k in range(3)]
    # PCA map
    sc = StandardScaler().fit(X[:cut])
    pca = PCA(n_components=2).fit(sc.transform(X[:cut]))
    Z = pca.transform(sc.transform(X))
    take = np.linspace(0, n - 1, min(n, 1200)).astype(int)
    out["pca"] = {"explained": [float(v) for v in pca.explained_variance_ratio_],
                  "loadings": [[float(v) for v in row] for row in pca.components_],
                  "points": [[round(float(Z[i, 0]), 3), round(float(Z[i, 1]), 3), round(float(y[i] * 100), 4)] for i in take]}
    # k-NN analog of the last day
    Xs = sc.transform(X)
    d = ((Xs[:-1] - Xs[-1]) ** 2).sum(axis=1)
    nn = np.argsort(d)[:50]
    nxt = y[nn + 1]                                        # the day AFTER each analog day
    out["analog"] = {"date": str(f.index[-1].date()), "k": 50, "mean": float(nxt.mean()), "p5": float(np.percentile(nxt, 5)),
                     "p95": float(np.percentile(nxt, 95)), "up": float((nxt > 0).mean()), "all_mean": float(y.mean()),
                     "dates": [str(f.index[i].date()) for i in nn[:8]]}
    return out


def _streak(win: np.ndarray) -> int:
    best = cur = 0
    for w in win:
        cur = 0 if w else cur + 1
        best = max(best, cur)
    return best


def mc_ml(paths: np.ndarray, capital: float, real_path: Optional[np.ndarray] = None, checkpoint: float = 0.25,
          seed: int = 0) -> Optional[Dict[str, Any]]:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.tree import export_text
    P = np.asarray(paths, float)
    n, T = P.shape
    if n < 40 or T < 12:
        return None
    peak = np.maximum.accumulate(P, axis=1)
    dd = np.where(peak > 0, (peak - P) / peak * 100, 0.0)
    maxdd = dd.max(axis=1)
    bad = (maxdd >= np.percentile(maxdd, 80)).astype(int)
    k = max(2, int(round((T - 1) * checkpoint)))
    steps = np.diff(P[:, :k + 1], axis=1)
    F = np.c_[(P[:, k] / capital - 1) * 100, dd[:, k], dd[:, :k + 1].max(axis=1), (steps > 0).mean(axis=1),
              [_streak(s > 0) for s in steps]]
    thr = float(np.percentile(maxdd, 80))
    # a path whose drawdown already passed the threshold at the checkpoint is bad by definition: predicting it is
    # trivial, so the classifiers only see paths that are not yet bad (the real early-warning question)
    open_ = F[:, 2] < thr
    Fo, bo = F[open_], bad[open_]
    half = len(Fo) // 2
    out: Dict[str, Any] = {"n_sims": n, "checkpoint_trades": k, "total_trades": T - 1, "bad_threshold_dd": thr,
                           "already_bad_share": float(1 - open_.mean()), "n_open": int(open_.sum()),
                           "labels": M_LABEL, "features": M_FEAT}
    if half >= 20 and len(set(bo[:half])) == 2 and len(set(bo[half:])) == 2:
        cl = _classify(Fo[:half], bo[:half], Fo[half:], bo[half:], seed)
        out["classifiers"] = [{k_: v for k_, v in c.items() if k_ != "_m"} for c in cl]
        from sklearn.tree import DecisionTreeClassifier
        rule = DecisionTreeClassifier(max_depth=2, min_samples_leaf=max(5, len(Fo) // 20), random_state=seed).fit(Fo, bo)
        out["warning_rule"] = export_text(rule, feature_names=M_FEAT, show_weights=True)
    reg = ols_hc1(maxdd, F)
    out["linear"] = {"r2": reg["r2"], "coef": [{"feature": a, "b": float(b), "t": float(t)} for a, b, t in zip(M_FEAT, reg["b"][1:], reg["t"][1:])]}
    cols = np.linspace(0, T - 1, min(50, T)).astype(int)
    S = P[:, cols] / capital
    km = KMeans(n_clusters=4, n_init=10, random_state=seed).fit(S)
    arch = []
    for j in range(4):
        ids = np.flatnonzero(km.labels_ == j)
        med = ids[np.argmin(((S[ids] - km.cluster_centers_[j]) ** 2).sum(axis=1))]
        arch.append({"k": j, "share": float(len(ids) / n), "median_final_pct": float(np.median((P[ids, -1] / capital - 1) * 100)),
                     "median_maxdd_pct": float(np.median(maxdd[ids])), "path": [round(float(v), 4) for v in S[med]]})
    out["archetypes"] = sorted(arch, key=lambda a: -a["median_final_pct"])
    out["x"] = [int(c) for c in cols]
    pca = PCA(n_components=min(3, len(cols))).fit(S)
    out["pca"] = {"explained": [float(v) for v in pca.explained_variance_ratio_],
                  "components": [[round(float(v), 5) for v in c] for c in pca.components_], "mean": [round(float(v), 4) for v in pca.mean_]}
    if real_path is not None and len(real_path) == T:
        zr = pca.transform((np.asarray(real_path, float)[cols] / capital)[None, :])[0]
        Z = pca.transform(S)
        out["pca"]["real_percentile"] = [float((Z[:, i] < zr[i]).mean()) for i in range(len(zr))]
    return out
