"""Eight classic machine-learning models on futures, with the protocol the literature requires
(reports/Học máy cổ điển trong quant.md): causal features, week-ahead labels, expanding walk-forward by year with a
purge of the labels that overlap the test year, scaling fitted on training rows only, money measured through the
same Dev backtest engine (vol target, costs), and the eight models deflated as eight trials.

Sample = one row per instrument per week (the last bar of each calendar week). Features at that bar use bars <= t.
Label y = (close at the next week's last bar - close now) / sigma_t, sigma_t = std of daily point changes over 63 bars.
Scores s in [-1, 1] (direction x conviction) are held for the following week."""
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from backend.app.core import workshop as ws
from backend.app.core.metrics import deflated_sharpe

FEATURES = ["r5", "r21", "r63", "r252", "chan63", "rsi14", "volratio", "gk_ratio", "clv20", "z20"]
LABELS = {"r5": "Lợi nhuận 1 tuần/σ", "r21": "1 tháng/σ", "r63": "3 tháng/σ", "r252": "12 tháng/σ",
          "chan63": "Vị trí kênh 63 ngày", "rsi14": "RSI 14", "volratio": "Vol 21/126 ngày", "gk_ratio": "Vol GK / vol đóng cửa",
          "clv20": "Dòng CLV 20 ngày", "z20": "Z-score 20 ngày"}
MODELS = ["linear", "logistic", "tree", "forest", "knn", "svm", "kmeans", "pca"]
NAMES = {"linear": "Linear regression", "logistic": "Logistic regression", "tree": "Decision tree (độ sâu 3)",
         "forest": "Random forest", "knn": "k-NN (k = 50)", "svm": "SVM (RBF)", "kmeans": "k-means (4 chế độ)",
         "pca": "PCA (3) + hồi quy"}


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Daily features; every column at bar t uses bars <= t only."""
    c, h, l, o, v = (df[k].astype(float) for k in ("close", "high", "low", "open", "volume"))
    d = c.diff()
    sig = d.rolling(63).std()
    f = pd.DataFrame(index=df.index)
    for n in (5, 21, 63, 252):
        f[f"r{n}"] = (c - c.shift(n)) / (sig * math.sqrt(n))
    hi, lo = h.rolling(63).max(), l.rolling(63).min()
    f["chan63"] = 2 * (c - lo) / (hi - lo).replace(0, np.nan) - 1
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = (100 - 100 / (1 + up / dn.replace(0, np.nan)) - 50) / 50
    f["volratio"] = d.rolling(21).std() / d.rolling(126).std() - 1
    gk = (0.5 * (h - l) ** 2 - (2 * math.log(2) - 1) * (c - o) ** 2).rolling(21).mean()
    f["gk_ratio"] = np.sqrt(gk.clip(lower=0)) / d.rolling(21).std() - 1
    clv = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    f["clv20"] = (clv * v).rolling(20).sum() / v.rolling(20).sum()
    f["z20"] = (c - c.rolling(20).mean()) / c.rolling(20).std()
    f["sigma"] = sig
    return f


def weekly_panel(frames: Dict[str, pd.DataFrame], end) -> pd.DataFrame:
    rows = []
    for sym, df in frames.items():
        df = df[df.index <= end]
        f = features(df)
        t = df.index.to_series()
        last = t.groupby(df.index.to_period("W")).transform("max") == t
        w = f[last.to_numpy()].copy()
        cw = df["close"][last.to_numpy()]
        w["y"] = (cw.shift(-1) - cw) / w["sigma"]
        w["label_end"] = cw.index.to_series().shift(-1)
        w["sym"] = sym
        rows.append(w)
    p = pd.concat(rows).dropna(subset=FEATURES + ["y", "label_end"])
    p = p[np.isfinite(p[FEATURES + ["y"]]).all(axis=1)]
    return p.sort_index()


def make_model(name: str, seed: int = 0):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    return {
        "linear": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
        "tree": lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=0.05, random_state=seed),
        "forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=0.02,
                                                 max_features="sqrt", random_state=seed, n_jobs=-1),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=50)),
        "svm": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale")),
        "kmeans": lambda: make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=10, random_state=seed)),
        "pca": lambda: make_pipeline(StandardScaler(), PCA(n_components=3), LinearRegression()),
    }[name]()


def fit_score(name: str, Xtr, ytr, Xte, seed: int = 0) -> np.ndarray:
    """Train on (Xtr, ytr) only and return scores in [-1, 1] for Xte."""
    m = make_model(name, seed)
    up = (ytr > 0).astype(int)
    if name in ("linear", "pca"):
        m.fit(Xtr, ytr)
        sd = np.std(m.predict(Xtr)) or 1.0
        return np.tanh(m.predict(Xte) / sd)
    if name == "svm":
        m.fit(Xtr, up)
        return np.tanh(m.decision_function(Xte))
    if name == "kmeans":
        lab = m.fit_predict(Xtr)
        sign = {k: float(np.sign(ytr[lab == k].mean())) if (lab == k).any() else 0.0 for k in range(4)}
        return np.array([sign[k] for k in m.predict(Xte)])
    m.fit(Xtr, up)
    return 2 * m.predict_proba(Xte)[:, 1] - 1


def walk_forward(panel: pd.DataFrame, min_years: int = 3, seed: int = 0) -> Dict[str, Any]:
    years = sorted(set(panel.index.year))
    preds = {m: pd.Series(np.nan, index=range(len(panel))) for m in MODELS}
    P = panel.reset_index().rename(columns={"index": "dt", panel.index.name or "dt": "dt"})
    folds = []
    for y in years[min_years:]:
        test = (P["dt"].dt.year == y).to_numpy()
        start = P["dt"][test].min()
        train = ((P["dt"] < start) & (P["label_end"] < start)).to_numpy()     # purge labels that reach into the test year
        if test.sum() < 20 or train.sum() < 100:
            continue
        Xtr, ytr, Xte = P.loc[train, FEATURES].to_numpy(), P.loc[train, "y"].to_numpy(), P.loc[test, FEATURES].to_numpy()
        for m in MODELS:
            preds[m][np.flatnonzero(test)] = fit_score(m, Xtr, ytr, Xte, seed)
        folds.append({"year": int(y), "train": int(train.sum()), "test": int(test.sum()),
                      "purged": int(((P["dt"] < start) & (P["label_end"] >= start)).sum())})
    return {"panel": P, "preds": preds, "folds": folds}


def _signals(P: pd.DataFrame, s: pd.Series, frames) -> Dict[str, np.ndarray]:
    out = {}
    for sym, df in frames.items():
        m = (P["sym"] == sym).to_numpy() & s.notna().to_numpy()
        daily = pd.Series(np.nan, index=df.index)
        daily.loc[P.loc[m, "dt"].to_numpy()] = s[m].to_numpy()
        out[sym] = daily.ffill().fillna(0.0).to_numpy()
    return out


def run(frames: Dict[str, pd.DataFrame], insts, is_end: str, capital: float = 1_000_000, target: float = 0.10,
        costs=None, seed: int = 0) -> Dict[str, Any]:
    from backend.app.core.multitest import holm, stepm
    costs = costs or {"commission": 2.5, "slippage_ticks": 1.0}
    end = pd.Timestamp(is_end)
    fr = {k: v[v.index <= end] for k, v in frames.items()}
    panel = weekly_panel(fr, end)
    wf = walk_forward(panel, seed=seed)
    P, preds = wf["panel"], wf["preds"]
    first = pd.Timestamp(f"{wf['folds'][0]['year']}-01-01")

    def money(sigs):
        P_ = ws.backtest(fr, insts, "", {"method": "vol_target", "target": target}, "weekly", costs, capital,
                         runner=lambda src, df: sigs[next(k for k, v in fr.items() if v is df)])
        net = (P_["gross"] - P_["cost"])
        return net[net.index >= first], P_

    hold_net, _ = money({k: np.ones(len(v)) for k, v in fr.items()})
    ts = {k: np.sign(features(v)["r252"].fillna(0)).to_numpy() for k, v in fr.items()}
    tsmom_net, _ = money(ts)
    rows, nets = [], {}
    for m in MODELS:
        s = preds[m]
        ok = s.notna().to_numpy()
        y = P["y"].to_numpy()[ok]
        sv = s.to_numpy()[ok]
        nz = sv != 0
        ic = float(spearmanr(sv, y).correlation) if nz.sum() > 10 else None
        net, P_ = money(_signals(P, s, fr))
        nets[m] = net
        st = ws.stats(net, capital)
        turn = float(P_["turn"][P_.index >= first].sum() / max(1e-9, len(net) / 252))
        rows.append({"model": m, "name": NAMES[m], "n": int(ok.sum()),
                     "hit": float(np.mean(np.sign(sv[nz]) == np.sign(y[nz]))) if nz.any() else None,
                     "ic": ic, "ic_t": None if ic is None else ic * math.sqrt(ok.sum()),
                     "sharpe": st.get("sharpe"), "sr_daily": st.get("sr_daily"), "max_dd": st.get("max_dd"),
                     "ann_ret": st.get("ann_ret"), "turnover": turn, "days": st.get("days"), "skew": st.get("skew"),
                     "kurt": st.get("kurt"),
                     "beta_corr": float(np.corrcoef(net, hold_net.reindex(net.index).fillna(0))[0, 1]) if net.std() > 0 else None})
    from scipy.stats import norm
    pv = [1.0 if r["ic_t"] is None else float(norm.sf(r["ic_t"])) for r in rows]   # one-sided: IC > 0
    for r, p, a in zip(rows, pv, holm(pv)):
        r["ic_p"], r["ic_p_holm"] = p, a
    srs = [r["sr_daily"] for r in rows if r["sr_daily"] is not None]
    for r in rows:
        r["dsr"] = (deflated_sharpe(r["sr_daily"], srs, r["days"], r["skew"], r["kurt"])
                    if r["sr_daily"] is not None and len(srs) >= 2 else None)
    M = pd.DataFrame(nets).fillna(0.0)
    hn = hold_net.reindex(M.index).fillna(0.0)
    rw = stepm((M.to_numpy() - hn.to_numpy()[:, None]) / capital, reps=1000)
    step = max(1, len(M) // 400)
    curves = {m: (M[m].cumsum() / capital).iloc[::step].tolist() for m in MODELS}
    curves["hold"] = (hn.cumsum() / capital).iloc[::step].tolist()
    curves["tsmom"] = (tsmom_net.reindex(M.index).fillna(0).cumsum() / capital).iloc[::step].tolist()
    yo = P["y"].to_numpy()[preds[MODELS[0]].notna().to_numpy()]
    return {"rows": rows, "base_up": float(np.mean(yo > 0)), "folds": wf["folds"], "n_samples": int(len(P)), "features": FEATURES, "labels": LABELS,
            "baselines": {"hold": ws.stats(hn, capital).get("sharpe"), "tsmom": ws.stats(tsmom_net, capital).get("sharpe")},
            "romano_wolf_vs_hold": [MODELS[j] for j in (rw or {}).get("rejected", [])],
            "dates": [str(d.date()) for d in M.index[::step]], "curves": curves,
            "explain": explain(P, wf["folds"], seed), "is_end": str(end.date())}


def explain(P: pd.DataFrame, folds, seed: int = 0) -> Dict[str, Any]:
    """Fitted on every fold's training rows except the last year, scored on the last year (held out):
    forest permutation importance, the depth-3 tree's rules, k-means regime profiles, PCA variance and loadings."""
    from sklearn.inspection import permutation_importance
    from sklearn.tree import export_text
    y_last = folds[-1]["year"]
    test = (P["dt"].dt.year == y_last).to_numpy()
    start = P["dt"][test].min()
    train = ((P["dt"] < start) & (P["label_end"] < start)).to_numpy()
    Xtr, ytr = P.loc[train, FEATURES].to_numpy(), P.loc[train, "y"].to_numpy()
    Xte, yte = P.loc[test, FEATURES].to_numpy(), P.loc[test, "y"].to_numpy()
    rf = make_model("forest", seed).fit(Xtr, (ytr > 0).astype(int))
    pi = permutation_importance(rf, Xte, (yte > 0).astype(int), n_repeats=30, random_state=seed, scoring="roc_auc")
    tree = make_model("tree", seed).fit(Xtr, (ytr > 0).astype(int))
    km = make_model("kmeans", seed).fit(Xtr)
    lab = km.predict(Xtr)
    scaler, kmm = km.steps[0][1], km.steps[1][1]
    centers = scaler.inverse_transform(kmm.cluster_centers_)
    regimes = [{"k": k, "n": int((lab == k).sum()), "mean_y": float(ytr[lab == k].mean()),
                "hit_up": float((ytr[lab == k] > 0).mean()), "center": {f: float(v) for f, v in zip(FEATURES, centers[k])}}
               for k in range(4)]
    pca = make_model("pca", seed).fit(Xtr, ytr).steps[1][1]
    return {"year": y_last,
            "importance": sorted([{"feature": f, "mean": float(m), "std": float(s)}
                                  for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std)], key=lambda r: -r["mean"]),
            "tree_rules": export_text(tree, feature_names=FEATURES, show_weights=True),
            "regimes": regimes,
            "pca": {"explained": [float(x) for x in pca.explained_variance_ratio_],
                    "loadings": [[float(x) for x in row] for row in pca.components_]}}
