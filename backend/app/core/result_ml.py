"""The eight classic ML methods used where they are strongest on a BACKTEST RESULT: as diagnostics, not as new
return forecasts (reports/Học máy cho kết quả backtest.md).

A) Trades (meta-labeling, López de Prado 2018 ch. 3): what was known at each entry -> did the trade win?
   Features at the entry bar, all causal: side, hour, weekday, trend and 20-bar move in ATR units signed by the trade's
   side, volatility regime (ATR14 / ATR100), position in the 20-bar channel signed by side.
   Chronological split: first 70% of trades train, last 30% test (never shuffled).
   - Logistic regression, decision tree (depth 3), random forest, k-NN, SVM: test AUC, and the meta-label payoff =
     mean P&L of the test trades each model would keep vs all test trades.
   - Linear regression: P&L on the features with HC1 (White) standard errors: which context moves P&L, linearly.
   - k-means (3 clusters, fitted on train): trade "types"; the same clusters' win rate and P&L on test show whether
     the type is stable.
   - PCA: how many independent dimensions the entry context really has.
   - Random forest permutation importance on the test trades; the tree's rules as text.
B) Optimization grid (structure of the search):
   - PCA on the correlation of the combinations' daily P&L: how many independent strategies the grid holds (k for 90%
     of variance), next to N_eff.
   - k-means on the first principal-component scores: families of combinations, each with its size, median fitness and a
     representative (closest to the centre).
   - Linear regression of fitness on standardized parameters and their squares: which parameter drives the result,
     and the curvature (a negative square term = an interior optimum).
   - k-NN smoothing of fitness in standardized parameter space: the best smoothed cell (a plateau) vs the raw best."""
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

FEAT = ["side", "hour", "weekday", "trend_atr", "move20_atr", "vol_regime", "chan20"]
FEAT_LABEL = {"side": "Hướng (+1 long, −1 short)", "hour": "Giờ vào lệnh", "weekday": "Thứ (0 = T2)",
              "trend_atr": "Lệch MA50 theo hướng lệnh (ATR)", "move20_atr": "Biến động 20 nến theo hướng lệnh (ATR)",
              "vol_regime": "ATR14 / ATR100", "chan20": "Vị trí kênh 20 nến theo hướng lệnh"}
CLASSIFIERS = ["logistic", "tree", "forest", "knn", "svm"]
CNAME = {"logistic": "Logistic regression", "tree": "Decision tree (độ sâu 3)", "forest": "Random forest",
         "knn": "k-NN", "svm": "SVM (RBF)"}


def _atr(h, l, c, n):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def trade_features(df: pd.DataFrame, trades: List[Dict[str, Any]]) -> pd.DataFrame:
    """Context known at each entry: bars up to the one BEFORE the entry bar (fills happen at the entry bar's open;
    hour and weekday are those of the entry bar, known at its open)."""
    h, l, c = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    a14, a100 = _atr(h, l, c, 14), _atr(h, l, c, 100)
    ma50 = pd.Series(c).rolling(50).mean().to_numpy()
    hi20, lo20 = pd.Series(h).rolling(20).max().to_numpy(), pd.Series(l).rolling(20).min().to_numpy()
    pos = {int(u): i for i, u in enumerate(df["unix_time"].to_numpy())}
    ts = pd.to_datetime(df["dt"]) if "dt" in df.columns else pd.to_datetime(df.index)
    rows = []
    for t in trades:
        i = pos.get(int(t["entry_unix"]))
        if i is None or i < 100 or t.get("open"):
            continue
        s = 1.0 if t["side"] == "BUY" else -1.0
        j = i - 1   # the last COMPLETED bar: an entry fills at the open of bar i, before its high/low/close exist
        rng = hi20[j] - lo20[j]
        rows.append({"side": s, "hour": ts.iloc[i].hour + ts.iloc[i].minute / 60, "weekday": ts.iloc[i].weekday(),
                     "trend_atr": s * (c[j] - ma50[j]) / a14[j], "move20_atr": s * (c[j] - c[j - 20]) / a14[j],
                     "vol_regime": a14[j] / a100[j], "chan20": s * (2 * (c[j] - lo20[j]) / rng - 1) if rng > 0 else 0.0,
                     "pnl": float(t["pnl"]), "entry_unix": int(t["entry_unix"])})
    f = pd.DataFrame(rows)
    return f[np.isfinite(f[FEAT + ["pnl"]]).all(axis=1)] if len(f) else f


def _model(name, n_train, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    leaf = max(5, n_train // 20)
    return {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            "tree": lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=leaf, random_state=seed),
            "forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=leaf,
                                                     random_state=seed, n_jobs=-1),
            "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=max(5, min(25, n_train // 5)))),
            "svm": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma="scale", probability=False))}[name]()


def ols_hc1(y, X):
    """OLS with White HC1 standard errors. X without constant; a constant is added. Returns per-column b, t."""
    X1 = np.c_[np.ones(len(X)), X]
    XtXi = np.linalg.pinv(X1.T @ X1)
    b = XtXi @ X1.T @ y
    e = y - X1 @ b
    n, k = X1.shape
    V = XtXi @ (X1.T * e ** 2) @ X1 @ XtXi * n / max(1, n - k)
    se = np.sqrt(np.maximum(np.diag(V), 1e-300))
    return {"b": b, "t": b / se, "r2": float(1 - e.var() / y.var()) if y.var() > 0 else 0.0}


def trades_ml(df: pd.DataFrame, trades: List[Dict[str, Any]], seed: int = 0, train_frac: float = 0.7) -> Dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import export_text
    F = trade_features(df, trades)
    n = len(F)
    if n:
        F = F.sort_values("entry_unix").reset_index(drop=True)
    if n < 60:
        raise ValueError(f"need at least 60 closed trades with 100 bars of history before entry, have {n}")
    cut = int(n * train_frac)
    tr, te = F.iloc[:cut], F.iloc[cut:]
    Xtr, Xte = tr[FEAT].to_numpy(), te[FEAT].to_numpy()
    ytr, yte = (tr["pnl"] > 0).astype(int).to_numpy(), (te["pnl"] > 0).astype(int).to_numpy()
    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        raise ValueError("every trade in the train or test part has the same outcome")
    models, out = {}, []
    for m in CLASSIFIERS:
        mdl = _model(m, cut, seed).fit(Xtr, ytr)
        score = mdl.decision_function(Xte) if m == "svm" else mdl.predict_proba(Xte)[:, 1]
        # keep a trade when the model rates it above the TRAINING base rate (a 0.5 cut keeps everything when most
        # trades win); SVM has no probability, so its cut is the median training score
        cut_ = float(np.median(mdl.decision_function(Xtr))) if m == "svm" else float(ytr.mean())
        keep = score > cut_
        from scipy.stats import mannwhitneyu
        p_auc = float(mannwhitneyu(score[yte == 1], score[yte == 0], alternative="greater").pvalue)   # AUC = U / (n1 n0)
        out.append({"model": m, "name": CNAME[m], "auc": float(roc_auc_score(yte, score)), "auc_p": p_auc,
                    "kept": int(keep.sum()), "kept_mean_pnl": float(te["pnl"][keep].mean()) if keep.any() else None,
                    "skipped_mean_pnl": float(te["pnl"][~keep].mean()) if (~keep).any() else None})
        models[m] = mdl
    from backend.app.core.multitest import holm
    for o, a in zip(out, holm([o["auc_p"] for o in out])):
        o["auc_p_holm"] = a
    sc = StandardScaler().fit(Xtr)
    lin = ols_hc1(tr["pnl"].to_numpy(), sc.transform(Xtr))
    pi = permutation_importance(models["forest"], Xte, yte, n_repeats=30, random_state=seed, scoring="roc_auc")
    km = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=seed)).fit(Xtr)
    ltr, lte = km.predict(Xtr), km.predict(Xte)
    cent = km.steps[0][1].inverse_transform(km.steps[1][1].cluster_centers_)
    clusters = [{"k": k, "train_n": int((ltr == k).sum()), "train_win": float(ytr[ltr == k].mean()) if (ltr == k).any() else None,
                 "train_pnl": float(tr["pnl"][ltr == k].mean()) if (ltr == k).any() else None,
                 "test_n": int((lte == k).sum()), "test_win": float(yte[lte == k].mean()) if (lte == k).any() else None,
                 "test_pnl": float(te["pnl"][lte == k].mean()) if (lte == k).any() else None,
                 "center": {f: float(v) for f, v in zip(FEAT, cent[k])}} for k in range(3)]
    pca = PCA().fit(sc.transform(Xtr))
    ev = pca.explained_variance_ratio_
    return {"n_trades": n, "n_train": cut, "n_test": n - cut, "base_win_test": float(yte.mean()),
            "all_test_mean_pnl": float(te["pnl"].mean()), "split_time": int(te["entry_unix"].iloc[0]),
            "classifiers": out, "labels": FEAT_LABEL, "features": FEAT,
            "linear": {"r2": lin["r2"], "coef": [{"feature": f, "b": float(b), "t": float(t)}
                                                 for f, b, t in zip(FEAT, lin["b"][1:], lin["t"][1:])]},
            "importance": sorted([{"feature": f, "mean": float(m), "std": float(s)}
                                  for f, m, s in zip(FEAT, pi.importances_mean, pi.importances_std)], key=lambda r: -r["mean"]),
            "tree_rules": export_text(models["tree"], feature_names=FEAT, show_weights=True),
            "clusters": clusters,
            "pca": {"explained": [float(x) for x in ev], "k90": int(np.searchsorted(np.cumsum(ev), 0.9) + 1)}}


def grid_structure(daily: List[np.ndarray], params: List[Dict[str, Any]], fitness: List[float], names: List[str],
                   all_params: Optional[List[Dict[str, Any]]] = None, all_fitness: Optional[List[float]] = None,
                   seed: int = 0) -> Optional[Dict[str, Any]]:
    """daily/params/fitness: the combinations whose daily P&L was kept (aligned lists).
    all_params/all_fitness: every evaluated combination (for the regression and smoothing, which need no P&L)."""
    from sklearn.cluster import KMeans
    out: Dict[str, Any] = {}
    D = [np.asarray(d, float) for d in daily]
    if len(D) >= 4:
        t = min(len(d) for d in D)
        X = np.array([d[:t] for d in D]).T
        live = X.std(axis=0) > 0
        X, P, Fv = X[:, live], [p for p, k in zip(params, live) if k], [f for f, k in zip(fitness, live) if k]
        if X.shape[1] >= 4:
            C = np.corrcoef(X, rowvar=False)
            lam, vec = np.linalg.eigh(C)
            lam, vec = lam[::-1], vec[:, ::-1]
            ev = np.clip(lam, 0, None) / max(1e-12, np.clip(lam, 0, None).sum())
            out["pca"] = {"explained": [float(x) for x in ev[:10]], "k90": int(np.searchsorted(np.cumsum(ev), 0.9) + 1),
                          "n": int(X.shape[1]), "avg_corr": float((C.sum() - len(C)) / (len(C) * (len(C) - 1)))}
            k = int(min(4, max(2, X.shape[1] // 5)))
            S = vec[:, :3] * np.sqrt(np.clip(lam[:3], 0, None))       # loadings = each combination's position
            km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(S)
            fams = []
            for j in range(k):
                idx = np.flatnonzero(km.labels_ == j)
                rep = idx[np.argmin(((S[idx] - km.cluster_centers_[j]) ** 2).sum(axis=1))]
                f = [Fv[i] for i in idx if np.isfinite(Fv[i])]
                fams.append({"k": j, "n": int(len(idx)), "median_fitness": float(np.median(f)) if f else None,
                             "best_fitness": float(max(f)) if f else None, "representative": P[rep],
                             "within_corr": float(np.mean(C[np.ix_(idx, idx)])) if len(idx) > 1 else 1.0})
            out["families"] = sorted(fams, key=lambda r: -(r["median_fitness"] if r["median_fitness"] is not None else -1e18))
    ap = all_params if all_params is not None else params
    af = np.asarray(all_fitness if all_fitness is not None else fitness, float)
    ok = np.isfinite(af)
    names = [n for n in names if len({p[n] for p in ap}) > 1]
    if names and ok.sum() >= 2 * len(names) + 3:
        Z = np.array([[float(p[n]) for n in names] for p in ap])
        mu, sd = Z.mean(axis=0), Z.std(axis=0)
        Zs = (Z - mu) / np.where(sd > 0, sd, 1)
        design = np.c_[Zs, Zs ** 2]
        r = ols_hc1(af[ok], design[ok])
        out["regression"] = {"r2": r["r2"], "terms": [{"term": t, "b": float(b), "t": float(tt)} for t, b, tt in
                                                      zip(names + [f"{n}²" for n in names], r["b"][1:], r["t"][1:])]}
        kk = int(min(9, max(2, ok.sum() // 3)))
        Zk = Zs[ok]
        dist = ((Zk[:, None, :] - Zk[None, :, :]) ** 2).sum(axis=2)
        nn = np.argsort(dist, axis=1)[:, :kk]                       # includes the cell itself
        smooth = af[ok][nn].mean(axis=1)
        idx_ok = np.flatnonzero(ok)
        i_s, i_r = idx_ok[int(np.argmax(smooth))], idx_ok[int(np.argmax(af[ok]))]
        out["knn"] = {"k": kk, "best_smoothed": {"params": ap[i_s], "smoothed": float(smooth.max()), "raw": float(af[i_s])},
                      "best_raw": {"params": ap[i_r], "raw": float(af[i_r]), "smoothed": float(smooth[np.argmax(af[ok])])}}
    return out or None
