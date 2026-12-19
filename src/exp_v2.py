"""Round 2 experiments: feature additions, XGB hyper-parameter search, CatBoost, shift stress.

Uses the same 5-fold split as round 1 (seed 42, stratified on event x time quartile) so all
numbers are directly comparable to reports/models/cv_results.csv.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cv import make_folds  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from run_models import build_design  # noqa: E402

OUT = ROOT / "reports" / "models"
OUT.mkdir(parents=True, exist_ok=True)


def add_extra(X: pd.DataFrame) -> pd.DataFrame:
    """Additional clinically motivated features derived from the engineered table."""
    X = X.copy()
    met = [f"METALOC{i}" for i in range(1, 7)]
    if all(c in X for c in met):
        X["MET_n_sites"] = X[met].fillna(0).sum(axis=1)
    rec = ["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]
    if all(c in X for c in rec):
        allna = X[rec].isna().all(axis=1)
        X["REC_n_pos"] = X[rec].sum(axis=1, skipna=True).where(~allna)
        X["REC_any_missing"] = X[rec].isna().any(axis=1).astype(float)
        X["REC_all_missing"] = allna.astype(float)
    if {"VS_WEIGHT_change", "VS_WEIGHT_base"} <= set(X.columns):
        wl = X["VS_WEIGHT_change"] / X["VS_WEIGHT_base"] * 100
        X["VS_weight_loss_5pct"] = np.where(wl.notna(), (wl <= -5).astype(float), np.nan)
        X["VS_weight_loss_10pct"] = np.where(wl.notna(), (wl <= -10).astype(float), np.nan)
    if "ECG_QTCFTIME_max" in X:
        X["ECG_qtcf_gt480"] = np.where(X["ECG_QTCFTIME_max"].notna(),
                                        (X["ECG_QTCFTIME_max"] > 480).astype(float), np.nan)
        X["ECG_qtcf_gt500"] = np.where(X["ECG_QTCFTIME_max"].notna(),
                                        (X["ECG_QTCFTIME_max"] > 500).astype(float), np.nan)
    if {"PM_any_prior", "PM_since_last_end", "PM_first_start_day", "PM_last_end_day"} <= set(X.columns):
        prior = X["PM_any_prior"] == 1
        X["PM_recent_365"] = np.where(prior, (X["PM_since_last_end"] <= 365).astype(float), np.nan)
        X["PM_recent_730"] = np.where(prior, (X["PM_since_last_end"] <= 730).astype(float), np.nan)
        X["PM_span_days"] = X["PM_last_end_day"] - X["PM_first_start_day"]
        X["PM_early_log"] = np.log(np.clip(-X["PM_first_start_day"], 1, None))
    if "ECOG_first" in X:
        X["ECOG_base_ge1"] = np.where(X["ECOG_first"].notna(),
                                       (X["ECOG_first"] >= 1).astype(float), np.nan)
    X["n_missing_row"] = X.isna().sum(axis=1).astype(float)
    return X


def xgb_predict(objective, Xtr, t, e, Xva, **kw):
    params = dict(eta=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.4,
                  min_child_weight=10, reg_lambda=2.0, tree_method="hist", seed=42,
                  eval_metric="cox-nloglik" if objective == "cox" else "aft-nloglik")
    params.update({k: v for k, v in kw.items() if k != "rounds"})
    rounds = kw.get("rounds", 400)
    if objective == "cox":
        dtr = xgb.DMatrix(Xtr, label=np.where(e == 1, t, -t), missing=np.nan)
        p = dict(params, objective="survival:cox")
        bst = xgb.train(p, dtr, num_boost_round=rounds)
        return bst.predict(xgb.DMatrix(Xva, missing=np.nan))
    dtr = xgb.DMatrix(Xtr, missing=np.nan)
    dtr.set_float_info("label_lower_bound", t.astype(float))
    dtr.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    p = dict(params, objective="survival:aft")
    bst = xgb.train(p, dtr, num_boost_round=rounds)
    return -bst.predict(xgb.DMatrix(Xva, missing=np.nan))


def cv_model(X, t, e, folds, objective, **kw):
    oof = np.zeros(len(X))
    for tr, va in folds:
        oof[va] = xgb_predict(objective, X[tr], t[tr], e[tr], X[va], **kw)
    return _c_index_one(oof, t, e), oof


def main():
    t0 = time.time()
    Xd, y, Xted, dropped = build_design()
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    folds = make_folds(t, e, n_splits=5, seed=42)
    Xv = Xd.to_numpy(float)

    Xv2_df = add_extra(Xd)
    Xv2 = Xv2_df.to_numpy(float)
    print(f"base design {Xd.shape}, v2 design {Xv2_df.shape}")

    results = []

    def rec(name, score, **info):
        results.append({"experiment": name, "cv_c_index": round(float(score), 4), **info})
        print(f"[{time.time()-t0:6.1f}s] {name:48s} C={score:.4f} {info}", flush=True)

    # ---- A. base vs v2 features (baseline params)
    base_cox, _ = cv_model(Xv, t, e, folds, "cox")
    base_aft, _ = cv_model(Xv, t, e, folds, "aft")
    rec("A base: xgb_cox baseline params", base_cox)
    rec("A base: xgb_aft baseline params", base_aft)
    v2_cox, _ = cv_model(Xv2, t, e, folds, "cox")
    v2_aft, _ = cv_model(Xv2, t, e, folds, "aft")
    rec("A v2 features: xgb_cox baseline params", v2_cox)
    rec("A v2 features: xgb_aft baseline params", v2_aft)

    # ---- B. hyper-parameter grids on v2 features
    grid = [
        dict(eta=0.03, max_depth=3, colsample_bytree=0.4, min_child_weight=10, subsample=0.8, reg_lambda=2.0, rounds=400),
        dict(eta=0.02, max_depth=3, colsample_bytree=0.4, min_child_weight=10, subsample=0.8, reg_lambda=2.0, rounds=600),
        dict(eta=0.05, max_depth=2, colsample_bytree=0.4, min_child_weight=10, subsample=0.8, reg_lambda=2.0, rounds=400),
        dict(eta=0.03, max_depth=2, colsample_bytree=0.3, min_child_weight=20, subsample=0.7, reg_lambda=5.0, rounds=600),
        dict(eta=0.03, max_depth=4, colsample_bytree=0.3, min_child_weight=20, subsample=0.8, reg_lambda=5.0, rounds=300),
        dict(eta=0.02, max_depth=2, colsample_bytree=0.2, min_child_weight=15, subsample=0.7, reg_lambda=10.0, rounds=800),
        dict(eta=0.02, max_depth=3, colsample_bytree=0.2, min_child_weight=5, subsample=0.9, reg_lambda=1.0, rounds=800),
        dict(eta=0.05, max_depth=3, colsample_bytree=0.6, min_child_weight=10, subsample=0.8, reg_lambda=2.0, rounds=300),
    ]
    best = {"cox": (-1, None), "aft": (-1, None)}
    for i, g in enumerate(grid):
        sc, _ = cv_model(Xv2, t, e, folds, "cox", **g)
        rec(f"B cox grid#{i} " + ",".join(f"{k}={v}" for k, v in g.items() if k != "rounds"), sc,
            **{k: v for k, v in g.items()})
        if sc > best["cox"][0]:
            best["cox"] = (sc, g)
        sa, _ = cv_model(Xv2, t, e, folds, "aft", **g)
        rec(f"B aft grid#{i} " + ",".join(f"{k}={v}" for k, v in g.items() if k != "rounds"), sa,
            **{k: v for k, v in g.items()})
        if sa > best["aft"][0]:
            best["aft"] = (sa, g)

    # ---- C. blend with tuned params
    gcox = best["cox"][1]
    gaft = best["aft"][1]
    scox, oof_cox = cv_model(Xv2, t, e, folds, "cox", **gcox)
    saft, oof_aft = cv_model(Xv2, t, e, folds, "aft", **gaft)
    rk = lambda a: rankdata(a) / len(a)
    blend = 0.5 * rk(oof_cox) + 0.5 * rk(oof_aft)
    sb = _c_index_one(blend, t, e)
    rec("C tuned blend: xgb_cox + xgb_aft", sb, cox=gcox, aft=gaft)

    # ---- D. shift stress: mask ECG QRS / PR features (always missing for STUDYTYPE=1)
    qrs_pr = [i for i, c in enumerate(Xd.columns) if ("QRSINTERV" in c or "PRINTERV" in c)]
    Xmasked = Xv2.copy()
    Xmasked[:, qrs_pr] = np.nan
    sc, oof_mcox = cv_model(Xmasked, t, e, folds, "cox", **gcox)
    sa, oof_maft = cv_model(Xmasked, t, e, folds, "aft", **gaft)
    rec(f"D shift-masked (mask {len(qrs_pr)} QRS/PR cols): cox", sc)
    rec(f"D shift-masked (mask {len(qrs_pr)} QRS/PR cols): aft", sa)
    rec("D shift-masked blend", _c_index_one(0.5 * rk(oof_mcox) + 0.5 * rk(oof_maft), t, e))

    # ---- E. full-fit importance audit (gain) on v2
    dtr = xgb.DMatrix(Xv2, label=np.where(e == 1, t, -t), missing=np.nan)
    p = dict(objective="survival:cox", eta=gcox.get("eta", 0.03), max_depth=gcox.get("max_depth", 3),
             subsample=gcox.get("subsample", 0.8), colsample_bytree=gcox.get("colsample_bytree", 0.4),
             min_child_weight=gcox.get("min_child_weight", 10), reg_lambda=gcox.get("reg_lambda", 2.0),
             tree_method="hist", seed=42)
    bst = xgb.train(p, dtr, num_boost_round=gcox.get("rounds", 400))
    imp = bst.get_score(importance_type="gain")
    imp = pd.Series(imp).reindex(Xv2_df.columns).fillna(0).sort_values(ascending=False)
    imp.to_csv(OUT / "importance_v2_gain.csv")
    print("top 30 gain:")
    print(imp.head(30).to_string())

    with open(OUT / "exp_v2_results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    print("total time", round(time.time() - t0, 1))


def _oof_cached(X, t, e, folds, objective, params):
    oof = np.zeros(len(X))
    for tr, va in folds:
        oof[va] = xgb_predict(objective, X[tr], t[tr], e[tr], X[va], **params)
    return oof


if __name__ == "__main__":
    main()
