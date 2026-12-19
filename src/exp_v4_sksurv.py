"""Screen scikit-survival models (Coxnet, RSF, GBSA) on the v3 design (seed 42), and
blend with the round-3 XGB/CatBoost OOF predictions for the same folds.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from common import OUT, SEED, zscore, oof_predictions
from cv import make_folds
from design_v3 import build_design_v3
from metrics import _c_index_one
from models import coxnet_fit, gbsa_fit, rsf_fit

warnings.filterwarnings("ignore")


def main():
    t0 = time.time()
    X, y, Xte, info = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)
    folds = make_folds(t, e, 5, SEED)

    oofs = {}
    rows = []

    def log(name, oof):
        oofs[name] = oof
        c = _c_index_one(oof, t, e)
        rows.append({"model": name, "full_c": round(c, 4)})
        print(f"{name:30s} full {c:.4f}  [{time.time()-t0:5.1f}s]", flush=True)

    log("coxnet(l1=0.5)", oof_predictions(coxnet_fit, Xv, t, e, folds))
    log("rsf(500,leaf15)", oof_predictions(rsf_fit, Xv, t, e, folds))

    gbsa_variants = [
        ("gbsa_150_d2", dict(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.7)),
        ("gbsa_250_d2_lr03", dict(n_estimators=250, learning_rate=0.03, max_depth=2, subsample=0.6)),
        ("gbsa_200_d1", dict(n_estimators=200, learning_rate=0.05, max_depth=1, subsample=0.7)),
    ]
    for name, kw in gbsa_variants:
        log(name, oof_predictions(lambda a, b, c, d, kw=kw: gbsa_fit(a, b, c, d, **kw), Xv, t, e, folds))

    # --- blend with round-3 OOFs (same folds/seed/design)
    prev = pd.read_csv(OUT / "exp_v3_models_oof.csv").set_index("USUBJID")
    prev = prev.reindex(X.index)
    for c in ["xgb_cox", "xgb_aft", "cat_aft_normal", "lgbm_ipcw_mean"]:
        if c in prev.columns:
            oofs[c] = prev[c].to_numpy()
    z = zscore

    combos = {
        "xgb3_zs": ["xgb_cox", "xgb_aft", "cat_aft_normal"],
        "xgb3+gbsa150": ["xgb_cox", "xgb_aft", "cat_aft_normal", "gbsa_150_d2"],
        "xgb3+gbsa250": ["xgb_cox", "xgb_aft", "cat_aft_normal", "gbsa_250_d2_lr03"],
        "xgb3+rsf": ["xgb_cox", "xgb_aft", "cat_aft_normal", "rsf(500,leaf15)"],
        "xgb3+rsf+gbsa150": ["xgb_cox", "xgb_aft", "cat_aft_normal", "rsf(500,leaf15)", "gbsa_150_d2"],
        "xgb3+coxnet": ["xgb_cox", "xgb_aft", "cat_aft_normal", "coxnet(l1=0.5)"],
    }
    for name, cols in combos.items():
        if not all(c in oofs for c in cols):
            continue
        bz = np.mean([z(oofs[c]) for c in cols], axis=0)
        log(f"blend_{name}_zs", bz)

    res = pd.DataFrame(rows).sort_values("full_c", ascending=False)
    res.to_csv(OUT / "exp_v4_sksurv.csv", index=False)
    pd.DataFrame(oofs).assign(USUBJID=X.index).to_csv(OUT / "exp_v4_sksurv_oof.csv", index=False)
    print(res.to_string(index=False))
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
