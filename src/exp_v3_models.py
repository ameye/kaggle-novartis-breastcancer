"""Round 3 model-family screen (seed 42, 5 folds) on the full_v3 design.

Models: XGB Cox, XGB AFT (distribution/scale variants), CatBoost SurvivalAft (interval labels),
LightGBM IPCW binary classifiers at 1/2/3 years, zero-dependency L2 Cox (timed), blends.
Logs full and trial-proxy OOF C.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

OUT = ROOT / "reports" / "models"
SEED = 42

COX_PARAMS = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.02, max_depth=3,
                  subsample=0.9, colsample_bytree=0.2, min_child_weight=5, reg_lambda=1.0,
                  tree_method="hist", seed=SEED)
AFT_PARAMS = dict(objective="survival:aft", eval_metric="aft-nloglik", eta=0.02, max_depth=2,
                  subsample=0.7, colsample_bytree=0.2, min_child_weight=15, reg_lambda=10.0,
                  tree_method="hist", seed=SEED)


def xgb_cox(Xtr, t, e, Xva, rounds=800, **over):
    p = dict(COX_PARAMS); p.update(over)
    d = xgb.DMatrix(Xtr, label=np.where(e == 1, t, -t), missing=np.nan)
    return xgb.train(p, d, num_boost_round=rounds).predict(xgb.DMatrix(Xva, missing=np.nan))


def xgb_aft(Xtr, t, e, Xva, rounds=800, **over):
    p = dict(AFT_PARAMS); p.update(over)
    d = xgb.DMatrix(Xtr, missing=np.nan)
    d.set_float_info("label_lower_bound", t.astype(float))
    d.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    return -xgb.train(p, d, num_boost_round=rounds).predict(xgb.DMatrix(Xva, missing=np.nan))


def km_surv(time, event):
    d = pd.DataFrame({"t": np.asarray(time, float), "e": np.asarray(event, int)}).sort_values("t")
    times, surv = [0.0], [1.0]
    s = 1.0
    for tt in np.sort(d.loc[d.e == 1, "t"].unique()):
        nr = int((d.t >= tt).sum())
        ne = int(((d.t == tt) & (d.e == 1)).sum())
        s *= 1.0 - ne / nr
        times.append(tt); surv.append(s)
    return np.array(times), np.array(surv)


def surv_at(times, surv, x):
    return float(surv[max(0, np.searchsorted(times, x, side="right") - 1)])


def ipcw_targets(t, e, h):
    """Binary outcome at horizon h with IPCW weights. Unknown (censored before h) -> NaN weight 0."""
    gt, gs = km_surv(t, 1 - e)  # censoring survival G(t)
    y = np.full(len(t), np.nan)
    w = np.zeros(len(t))
    for i in range(len(t)):
        if e[i] == 1 and t[i] <= h:
            y[i] = 1.0
            w[i] = 1.0 / max(surv_at(gt, gs, t[i]), 1e-3)
        elif t[i] > h:
            y[i] = 0.0
            w[i] = 1.0 / max(surv_at(gt, gs, h), 1e-3)
    return y, w


def main():
    t0 = time.time()
    X, y, Xte, info = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)
    tr = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False).set_index("USUBJID").loc[X.index]
    ecog = pd.read_csv(ROOT / "data" / "train" / "ECOG.csv").sort_values(["USUBJID", "ECOGDAY"])
    ecog_first = ecog.groupby("USUBJID")["ECOG"].first().reindex(X.index)
    rec = tr[["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]]
    proxy = (tr["META"].eq(1) & ecog_first.le(1) & rec.notna().all(axis=1)).to_numpy()
    folds = make_folds(t, e, 5, SEED)
    print(f"design {X.shape} | n={len(t)} events={e.sum()} proxy={proxy.sum()}", flush=True)

    oofs = {}
    rows = []

    def log(name, oof):
        oofs[name] = oof
        c = _c_index_one(oof, t, e)
        cp = _c_index_one(oof[proxy], t[proxy], e[proxy])
        rows.append({"model": name, "full_c": round(c, 4), "proxy_c": round(cp, 4)})
        print(f"{name:38s} full {c:.4f} | proxy {cp:.4f}  [{time.time()-t0:5.1f}s]", flush=True)

    def cv_loop(fn):
        oof = np.zeros(len(t))
        for trn, va in folds:
            oof[va] = fn(Xv[trn], t[trn], e[trn], Xv[va])
        return oof

    # --- XGB baseline pair
    oofs["xgb_cox"] = cv_loop(xgb_cox); log("xgb_cox", oofs["xgb_cox"])
    oofs["xgb_aft"] = cv_loop(xgb_aft); log("xgb_aft", oofs["xgb_aft"])

    # --- XGB AFT distribution / scale variants
    for dist in ["logistic", "extreme"]:
        for scale in [1.0, 2.0]:
            nm = f"xgb_aft_{dist}_s{scale}"
            log(nm, cv_loop(lambda a, b, c, d, dist=dist, scale=scale:
                            xgb_aft(a, b, c, d, aft_loss_distribution=dist,
                                    aft_loss_distribution_scale=scale)))
    for scale in [0.5, 1.5]:
        nm = f"xgb_aft_normal_s{scale}"
        log(nm, cv_loop(lambda a, b, c, d, scale=scale:
                        xgb_aft(a, b, c, d, aft_loss_distribution="normal",
                                aft_loss_distribution_scale=scale)))

    # --- CatBoost SurvivalAft with interval labels [t, t] event / [t, -1] censored
    from catboost import CatBoostRegressor

    def cat_aft(Xtr, ttr, etr, Xva, dist="Normal", scale=1.0, iters=300):
        yy = np.column_stack([ttr, np.where(etr == 1, ttr, -1.0)])
        m = CatBoostRegressor(loss_function=f"SurvivalAft:dist={dist};scale={scale}", iterations=iters,
                              depth=4, learning_rate=0.05, l2_leaf_reg=8.0, random_seed=SEED,
                              thread_count=3, verbose=0)
        m.fit(Xtr, yy)
        return -m.predict(Xva)

    log("cat_aft_normal", cv_loop(lambda a, b, c, d: cat_aft(a, b, c, d, "Normal", 1.0)))
    log("cat_aft_logistic", cv_loop(lambda a, b, c, d: cat_aft(a, b, c, d, "Logistic", 1.0)))

    # --- LightGBM IPCW binary classifiers at 1y / 2y / 3y
    from lightgbm import LGBMClassifier

    for h in [365, 730, 1095]:
        oof_h = np.zeros(len(t))
        for trn, va in folds:
            yt, wt = ipcw_targets(t[trn], e[trn], h)
            keep = ~np.isnan(yt)
            clf = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.2, reg_lambda=5.0,
                                 random_state=SEED, n_jobs=3, verbose=-1)
            clf.fit(Xv[trn][keep], yt[keep], sample_weight=wt[keep])
            oof_h[va] = clf.predict_proba(Xv[va])[:, 1]
        log(f"lgbm_ipcw_{h}d", oof_h)

    ipcw_blend = np.mean([rankdata(oofs[f"lgbm_ipcw_{h}d"]) / len(t) for h in [365, 730, 1095]], axis=0)
    log("lgbm_ipcw_mean", ipcw_blend)

    # --- zero-dependency L2 Cox timing check (one fold) then 5-fold if feasible
    try:
        from cox_l2 import L2Cox
        t1 = time.time()
        trn, va = folds[0]
        m = L2Cox(l2=30.0, max_iter=100).fit(Xv[trn], t[trn], e[trn])
        c1 = _c_index_one(m.predict(Xv[va]), t[va], e[va])
        dt = time.time() - t1
        print(f"L2Cox single fold: C={c1:.4f}, {dt:.1f}s, niter={m.opt_.nit}", flush=True)
        if dt < 30:
            oof = np.zeros(len(t))
            for trn, va in folds:
                oof[va] = L2Cox(l2=30.0, max_iter=100).fit(Xv[trn], t[trn], e[trn]).predict(Xv[va])
            log("l2cox_30", oof)
        else:
            rows.append({"model": "l2cox_30 (too slow: %.1fs/fold, skipped)" % dt,
                         "full_c": round(c1, 4), "proxy_c": np.nan})
    except Exception as ex:
        print("l2cox failed:", type(ex).__name__, str(ex)[:200], flush=True)

    # --- blend candidates (rank average)
    rk = lambda a: rankdata(a) / len(a)
    base = ["xgb_cox", "xgb_aft"]
    log("blend_xgb_cox_aft", 0.5 * rk(oofs["xgb_cox"]) + 0.5 * rk(oofs["xgb_aft"]))
    for nm in ["cat_aft_normal", "lgbm_ipcw_mean"]:
        log(f"blend_cox_aft_{nm}", np.mean([rk(oofs[k]) for k in ["xgb_cox", "xgb_aft", nm]], axis=0))
    log("blend_4_cox_aft_cat_ipcw",
        np.mean([rk(oofs[k]) for k in ["xgb_cox", "xgb_aft", "cat_aft_normal", "lgbm_ipcw_mean"]], axis=0))
    log("blend_all_6_best",
        np.mean([rk(oofs[k]) for k in ["xgb_cox", "xgb_aft", "cat_aft_normal", "lgbm_ipcw_mean",
                                       "xgb_aft_logistic_s1.0", "xgb_aft_extreme_s1.0"]], axis=0))

    res = pd.DataFrame(rows).sort_values("full_c", ascending=False)
    res.to_csv(OUT / "exp_v3_models.csv", index=False)
    pd.DataFrame(oofs).assign(USUBJID=X.index).to_csv(OUT / "exp_v3_models_oof.csv", index=False)

    # OOF rank correlation matrix
    corr = pd.DataFrame({k: rankdata(v) for k, v in oofs.items()}).corr(method="spearman").round(2)
    corr.to_csv(OUT / "exp_v3_oof_rank_corr.csv")
    print(res.to_string(index=False))
    print("total time", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
