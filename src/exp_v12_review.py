"""Round 12 — feature importance + collinearity/VIF audit (for review, not submission).

Answers: which engineered features actually drive the ranking (importance across all 5 tree/linear
models), and where is the design matrix collinear (pairwise correlation + VIF on the top features).
Collinearity matters here because the 581-column design is heavily engineered from 8 longitudinal
tables — many near-duplicate aggregates (mean/min/max/last/first of the same variable, STAGEINIT vs
STAGEBSL, the 3 receptor statuses, ECOG variants) inflate VIF and dilute the linear members
(Coxnet, panel) and add noise to the trees.

Outputs:
  reports/models/review_importance.json  — consolidated importance + per-model top-30
  reports/models/review_collinearity.json — top correlated pairs + VIF table
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import xgboost as xgb  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from design_v3 import build_design_v3  # noqa: E402

SEED = 42


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


def fit_xgb_cox(X, t, e, names):
    p = P("xgb_cox")
    d = xgb.DMatrix(X, label=np.where(e == 1, t, -t), feature_names=names, missing=np.nan)
    b = xgb.train({"objective": "survival:cox", "eval_metric": "cox-nloglik",
                   "eta": 0.02, "tree_method": "hist", "seed": SEED,
                   **{k: p[k] for k in ["max_depth", "subsample", "colsample_bytree",
                                        "min_child_weight", "reg_lambda"]}},
                  d, num_boost_round=p["rounds"])
    return dict(b.get_score(importance_type="gain"))


def fit_xgb_aft(X, t, e, names):
    p = P("xgb_aft")
    d = xgb.DMatrix(X, feature_names=names, missing=np.nan)
    d.set_float_info("label_lower_bound", t.astype(float))
    d.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    b = xgb.train({"objective": "survival:aft", "eval_metric": "aft-nloglik",
                   "eta": 0.02, "tree_method": "hist", "seed": SEED,
                   **{k: p[k] for k in ["max_depth", "subsample", "colsample_bytree",
                                        "min_child_weight", "reg_lambda"]}},
                  d, num_boost_round=p["rounds"])
    return dict(b.get_score(importance_type="gain"))


def fit_cat(X, t, e):
    from catboost import CatBoostRegressor
    p = P("cat_aft")
    labels = np.column_stack([t, np.where(e == 1, t, -1.0)])
    m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=p["iters"],
                          depth=p["depth"], learning_rate=p["learning_rate"],
                          l2_leaf_reg=p["l2_leaf_reg"], random_seed=SEED, thread_count=3, verbose=0)
    m.fit(X, labels)
    return np.asarray(m.get_feature_importance()).ravel()


def fit_rsf(X, t, e):
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
    p = P("rsf")
    imp = SimpleImputer(strategy="median").fit(X)
    m = RandomSurvivalForest(n_estimators=p["n_estimators"], min_samples_leaf=p["min_samples_leaf"],
                             max_features=p["max_features"], n_jobs=-1, random_state=SEED)
    m.fit(imp.transform(X), Surv.from_arrays(e.astype(bool), t))
    return m.feature_importances_


def fit_coxnet(X, t, e):
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    p = P("coxnet")
    pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    Xt = pre.fit_transform(X)
    m = CoxnetSurvivalAnalysis(l1_ratio=p["l1_ratio"], n_alphas=30,
                               alpha_min_ratio=p["alpha_min_ratio"], max_iter=100000)
    m.fit(Xt, Surv.from_arrays(e.astype(bool), t))
    return np.abs(np.asarray(m.coef_).ravel())


def vif(df, cols):
    """VIF on the given columns of a median-imputed DataFrame."""
    Xi = df[cols].values
    out = {}
    for j, c in enumerate(cols):
        y = Xi[:, j]
        Xo = np.delete(Xi, j, axis=1)
        r2 = LinearRegression().fit(Xo, y).score(Xo, y)
        out[c] = 1.0 / (1.0 - r2 + 1e-12)
    return out


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)
    names = list(X.columns)
    n, p = Xv.shape
    print(f"design {Xv.shape}, events {int(e.sum())}")

    # ---- feature importance (fit on full train; importance does not need OOF)
    imp = {}
    imp["xgb_cox"] = fit_xgb_cox(Xv, t, e, names)
    imp["xgb_aft"] = fit_xgb_aft(Xv, t, e, names)
    imp["cat_aft"] = dict(zip(names, fit_cat(Xv, t, e)))
    # note: sksurv RandomSurvivalForest does not expose feature_importances_ (NotImplementedError)
    imp["coxnet"] = dict(zip(names, np.abs(fit_coxnet(Xv, t, e))))

    # consolidate: normalise each model's importance to [0,1] and average
    def norm(d):
        m = max(d.values())
        return {k: v / m for k, v in d.items()} if m > 0 else d

    cons = {}
    for k in names:
        cons[k] = float(np.mean([norm(imp[m]).get(k, 0.0) for m in imp]))
    top = sorted(cons, key=cons.get, reverse=True)
    print("\ntop-25 consolidated feature importance:")
    for i, k in enumerate(top[:25], 1):
        print(f"  {i:2d}. {k:34s} {cons[k]:.3f}")

    # ---- collinearity: full pairwise correlation (median-imputed)
    Xi = SimpleImputer(strategy="median").fit_transform(Xv)
    C = np.corrcoef(Xi.T)
    np.fill_diagonal(C, 0.0)
    hi = np.argwhere(np.abs(C) > 0.90)
    pairs = []
    for i, j in hi:
        if i < j:
            pairs.append((names[i], names[j], float(C[i, j])))
    pairs.sort(key=lambda r: -abs(r[2]))
    print(f"\n{len(pairs)} feature pairs with |r| > 0.90")
    for a, b, r in pairs[:30]:
        print(f"  r={r:+.3f}  {a}  <->  {b}")

    # ---- VIF on the top-40 consolidated features
    top40 = top[:40]
    vifs = vif(pd.DataFrame(Xi, columns=names), top40)
    vif_sorted = sorted(vifs.items(), key=lambda kv: -kv[1])
    print("\nVIF on top-40 features (highest first):")
    for k, v in vif_sorted[:20]:
        print(f"  {k:34s} {v:8.1f}")

    out = {
        "consolidated_top50": [(k, cons[k]) for k in top[:50]],
        "per_model_top30": {m: sorted(imp[m], key=imp[m].get, reverse=True)[:30] for m in imp},
        "corr_pairs_gt09": pairs,
        "vif_top40": dict(vif_sorted),
    }
    (ROOT / "reports" / "models" / "review_importance.json").write_text(json.dumps(out, indent=1))
    print("\nsaved review_importance.json", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
