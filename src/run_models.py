"""CV benchmarking of survival models for the Novartis breast-cancer competition.

Models (all evaluated with the exact Harrell C on out-of-fold predictions, same folds):
  - single_feature    prior-therapy timing as a hand-built score
  - coxnet            elastic-net Cox (penalised, one-hot baseline categoricals)
  - rsf               Random Survival Forest
  - gbsa              Gradient Boosting Survival Analysis (component-wise least squares)
  - xgb_cox           XGBoost survival:cox
  - xgb_aft           XGBoost survival:aft
  - blend             rank average of coxnet + xgb_cox + rsf

Outputs: reports/models/cv_results.csv, reports/models/cv_results.md, oof predictions,
test placeholder predictions (for format check).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from build_features import build_datasets  # noqa: E402
from cv import fold_scores, make_folds  # noqa: E402
from metrics import _c_index_one  # noqa: E402

from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest  # noqa: E402
from sksurv.linear_model import CoxnetSurvivalAnalysis  # noqa: E402
from sksurv.util import Surv  # noqa: E402
import xgboost as xgb  # noqa: E402

OUT = ROOT / "reports" / "models"
OUT.mkdir(parents=True, exist_ok=True)

CATS = ["ETHNIC", "AGEGROUP", "STAGEINIT", "STAGEBSL", "HISTGRAD", "MENOSTAT"]
SEED = 42


def build_design():
    X, y, Xte = build_datasets(ROOT / "data")
    Xte = Xte.reindex(columns=X.columns)
    # drop train-constant columns (zero learnable signal, active in hidden STUDYTYPE=1)
    nun = X.nunique(dropna=True)
    keep = nun[nun > 1].index.tolist()
    dropped = [c for c in X.columns if c not in keep]
    Xd, Xted = X[keep].copy(), Xte[keep].copy()
    # one-hot baseline categoricals with fixed categories (train ∪ test)
    for c in CATS:
        if c not in Xd.columns:
            continue
        cats = sorted(set(Xd[c].dropna().unique()) | set(Xted[c].dropna().unique()))
        dd = pd.get_dummies(pd.Categorical(Xd[c], categories=cats), prefix=c, dummy_na=True)
        dd.index = Xd.index
        dt = pd.get_dummies(pd.Categorical(Xted[c], categories=cats), prefix=c, dummy_na=True)
        dt.index = Xted.index
        Xd = pd.concat([Xd.drop(columns=[c]), dd], axis=1)
        Xted = pd.concat([Xted.drop(columns=[c]), dt.reindex(columns=dd.columns, fill_value=0)], axis=1)
    Xted = Xted.reindex(columns=Xd.columns, fill_value=0)
    return Xd, y, Xted, dropped


def _y_surv(event, time):
    return Surv.from_arrays(event.astype(bool), time.astype(float))


# ---------------------------------------------------------------- model fitters
def fit_predict_coxnet(Xtr, ttr, etr, Xva, Xtest, l1_ratio=0.5, inner_folds=None):
    """Elastic-net Cox with inner-CV alpha selection (no leakage)."""
    ytr = _y_surv(etr, ttr)

    def path_fit(Xi, yi, n_alphas=40, alphas=None):
        pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        Xi = pre.fit_transform(Xi)
        if alphas is not None:
            m = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=alphas, max_iter=100000)
        else:
            m = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, n_alphas=n_alphas,
                                       alpha_min_ratio=0.02, max_iter=100000)
        m.fit(Xi, yi)
        return pre, m

    # inner CV to select alpha
    scores = {}
    for itr, iva in inner_folds:
        pre_i, m_i = path_fit(Xtr[itr], ytr[itr], n_alphas=30)
        Xv = pre_i.transform(Xtr[iva])
        for a in m_i.alphas_:
            p = m_i.predict(Xv, alpha=a)
            scores.setdefault(float(a), []).append(_c_index_one(p, ttr[iva], etr[iva]))
    best_alpha = max(scores, key=lambda a: np.mean(scores[a]))

    pre, m = path_fit(Xtr, ytr, alphas=[best_alpha])
    va_pred = m.predict(pre.transform(Xva), alpha=best_alpha)
    te_pred = m.predict(pre.transform(Xtest), alpha=best_alpha)
    n_active = int(np.sum(m.coef_ != 0))
    return va_pred, te_pred, {"alpha": best_alpha, "n_active": n_active}


def fit_predict_rsf(Xtr, ttr, etr, Xva, Xtest):
    ytr = _y_surv(etr, ttr)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    m = RandomSurvivalForest(n_estimators=400, min_samples_leaf=15, max_features="sqrt",
                             n_jobs=-1, random_state=SEED)
    m.fit(imp.transform(Xtr), ytr)
    return m.predict(imp.transform(Xva)), m.predict(imp.transform(Xtest)), {}


def fit_predict_gbsa(Xtr, ttr, etr, Xva, Xtest):
    ytr = _y_surv(etr, ttr)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    m = GradientBoostingSurvivalAnalysis(n_estimators=150, learning_rate=0.05, max_depth=2,
                                         subsample=0.7, random_state=SEED)
    m.fit(imp.transform(Xtr), ytr)
    return m.predict(imp.transform(Xva)), m.predict(imp.transform(Xtest)), {}


def _xgb_cox(Xtr, ttr, etr, n_rounds=400):
    d = xgb.DMatrix(Xtr, label=np.where(etr == 1, ttr, -ttr), missing=np.nan)
    params = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.03,
                  max_depth=3, subsample=0.8, colsample_bytree=0.4, min_child_weight=10,
                  reg_lambda=2.0, tree_method="hist", seed=SEED)
    return xgb.train(params, d, num_boost_round=n_rounds)


def fit_predict_xgb_cox(Xtr, ttr, etr, Xva, Xtest):
    bst = _xgb_cox(Xtr, ttr, etr)
    return bst.predict(xgb.DMatrix(Xva)), bst.predict(xgb.DMatrix(Xtest)), {}


def _xgb_aft(Xtr, ttr, etr, n_rounds=400):
    d = xgb.DMatrix(Xtr)
    lb = ttr.astype(float)
    ub = np.where(etr == 1, ttr.astype(float), np.inf)
    d.set_float_info("label_lower_bound", lb)
    d.set_float_info("label_upper_bound", ub)
    params = dict(objective="survival:aft", eval_metric="aft-nloglik", eta=0.03,
                  max_depth=3, subsample=0.8, colsample_bytree=0.4, min_child_weight=10,
                  reg_lambda=2.0, tree_method="hist", seed=SEED)
    return xgb.train(params, d, num_boost_round=n_rounds)


def fit_predict_xgb_aft(Xtr, ttr, etr, Xva, Xtest):
    bst = _xgb_aft(Xtr, ttr, etr)
    # AFT predicts survival time -> higher = longer survival -> risk = -prediction
    return -bst.predict(xgb.DMatrix(Xva)), -bst.predict(xgb.DMatrix(Xtest)), {}


def main():
    t0 = time.time()
    Xd, y, Xted, dropped = build_design()
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    print(f"design: {Xd.shape[1]} columns (dropped {len(dropped)} train-constant); n={len(Xd)}")
    folds = make_folds(t, e, n_splits=5, seed=SEED)
    Xv = Xd.to_numpy(float)
    Xtv = Xted.to_numpy(float)

    results = []
    oofs, test_preds = {}, {}

    def add(name, oof, te, notes=""):
        overall, per = fold_scores(oof, t, e, folds)
        results.append({"model": name, "cv_c_index": round(float(overall), 4),
                        "fold_mean": round(float(np.mean(per)), 4),
                        "fold_sd": round(float(np.std(per)), 4),
                        "notes": notes})
        oofs[name] = oof
        test_preds[name] = te
        print(f"{name:14s} OOF C={overall:.4f}  folds {np.round(per, 3)}  {notes}")

    # ---- 0. hand-built single-feature score: prior therapy timing (strongest univariate)
    # PM_first_start_day: higher (more recent start) = higher risk; no prior therapy = lowest risk
    f = Xd["PM_first_start_day"] if "PM_first_start_day" in Xd else Xd["PM_last_end_day"]
    te_f = Xted[f.name] if f.name in Xted else pd.Series(0.0, index=Xted.index)
    oof1 = f.fillna(-1e6).to_numpy(float)
    te1 = te_f.fillna(-1e6).to_numpy(float)
    add("single_prior", oof1, te1, "PM_first_start_day, no-prior=lowest risk")

    # ---- 1. Coxnet (inner-CV alpha), per outer fold
    oof = np.zeros(len(Xd)); te_parts = []
    for k, (tr, va) in enumerate(folds):
        inner = make_folds(t[tr], e[tr], n_splits=3, seed=SEED + k)
        pv, pt, info = fit_predict_coxnet(Xv[tr], t[tr], e[tr], Xv[va], Xtv,
                                          l1_ratio=0.5, inner_folds=inner)
        oof[va] = pv; te_parts.append(pt)
    add("coxnet", oof, np.mean(te_parts, axis=0), "l1_ratio=0.5, inner-CV alpha")
    print("  coxnet time", round(time.time() - t0, 1))

    # ---- 2. RSF
    oof = np.zeros(len(Xd)); te_parts = []
    for tr, va in folds:
        pv, pt, _ = fit_predict_rsf(Xv[tr], t[tr], e[tr], Xv[va], Xtv)
        oof[va] = pv; te_parts.append(pt)
    add("rsf", oof, np.mean(te_parts, axis=0), "400 trees, leaf 15")
    print("  rsf time", round(time.time() - t0, 1))

    # ---- 3. GBSA
    oof = np.zeros(len(Xd)); te_parts = []
    for tr, va in folds:
        pv, pt, _ = fit_predict_gbsa(Xv[tr], t[tr], e[tr], Xv[va], Xtv)
        oof[va] = pv; te_parts.append(pt)
    add("gbsa", oof, np.mean(te_parts, axis=0), "150 comps, lr .05, depth 2")
    print("  gbsa time", round(time.time() - t0, 1))

    # ---- 4. XGB Cox
    oof = np.zeros(len(Xd)); te_parts = []
    for tr, va in folds:
        pv, pt, _ = fit_predict_xgb_cox(Xv[tr], t[tr], e[tr], Xv[va], Xtv)
        oof[va] = pv; te_parts.append(pt)
    add("xgb_cox", oof, np.mean(te_parts, axis=0), "eta .03, depth 3, 400 rounds")
    print("  xgb_cox time", round(time.time() - t0, 1))

    # ---- 5. XGB AFT
    oof = np.zeros(len(Xd)); te_parts = []
    for tr, va in folds:
        pv, pt, _ = fit_predict_xgb_aft(Xv[tr], t[tr], e[tr], Xv[va], Xtv)
        oof[va] = pv; te_parts.append(pt)
    add("xgb_aft", oof, np.mean(te_parts, axis=0), "eta .03, depth 3, 400 rounds")
    print("  xgb_aft time", round(time.time() - t0, 1))

    # ---- 6. rank-average blends
    from scipy.stats import rankdata

    def rk(a):
        return rankdata(a) / len(a)

    for combo in [("coxnet", "xgb_cox", "rsf"), ("coxnet", "xgb_cox", "rsf", "gbsa")]:
        parts = [rk(oofs[m]) for m in combo if m in oofs]
        oof_b = np.mean(parts, axis=0)
        te_b = np.mean([rk(test_preds[m]) for m in combo if m in oofs], axis=0)
        add("blend_" + "+".join(combo), oof_b, te_b, "rank average")

    res = pd.DataFrame(results).sort_values("cv_c_index", ascending=False).reset_index(drop=True)
    res.to_csv(OUT / "cv_results.csv", index=False)
    pd.DataFrame(oofs).assign(USUBJID=Xd.index).to_csv(OUT / "oof_predictions.csv", index=False)
    pd.DataFrame(test_preds).assign(USUBJID=Xted.index).to_csv(OUT / "test_placeholder_predictions.csv", index=False)

    with open(OUT / "cv_results.md", "w") as fh:
        fh.write("# Survival model CV results (train, STUDYTYPE = 2, 5-fold stratified on event × time quartile)\n\n")
        fh.write(res.to_markdown(index=False))
        fh.write("\n\nMetric: Harrell's C (higher = better), pooled out-of-fold predictions; fold_mean/sd across 5 folds.\n")
    print(res.to_string(index=False))
    print("total time", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
