"""Round 3 model-family screen (seed 42, 5 folds) on the full_v3 design.

Models: XGB Cox, XGB AFT (distribution/scale variants), CatBoost SurvivalAft (interval labels),
LightGBM IPCW binary classifiers at 1/2/3 years, zero-dependency L2 Cox (timed), blends.
Logs full and trial-proxy OOF C.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import OUT, SEED, rank01, trial_proxy_mask
from cv import make_folds
from design_v3 import build_design_v3
from metrics import _c_index_one
from models import cat_aft, xgb_aft, xgb_cox

warnings.filterwarnings("ignore")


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
    folds = make_folds(t, e, 5, SEED)
    proxy = trial_proxy_mask(X.index)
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

    ipcw_blend = np.mean([rank01(oofs[f"lgbm_ipcw_{h}d"]) for h in [365, 730, 1095]], axis=0)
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
    rk = rank01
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
