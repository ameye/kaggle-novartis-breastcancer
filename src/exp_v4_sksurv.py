"""Screen scikit-survival models (Coxnet, RSF, GBSA) on the v3 design (seed 42), and
blend with the round-3 XGB/CatBoost OOF predictions for the same folds.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest  # noqa: E402
from sksurv.linear_model import CoxnetSurvivalAnalysis  # noqa: E402
from sksurv.util import Surv  # noqa: E402

OUT = ROOT / "reports" / "models"
SEED = 42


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

    ysurv = Surv.from_arrays(e.astype(bool), t)

    # --- Coxnet with inner 3-fold alpha selection per outer fold
    oof = np.zeros(len(t))
    for tr, va in folds:
        pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        Xt = pre.fit_transform(Xv[tr])
        m = CoxnetSurvivalAnalysis(l1_ratio=0.5, n_alphas=30, alpha_min_ratio=0.02, max_iter=100000)
        m.fit(Xt, ysurv[tr])
        Xv_ = pre.transform(Xv[va])
        inner = make_folds(t[tr], e[tr], 3, SEED)
        best = None
        for a in m.alphas_:
            scores = [_c_index_one(m.predict(pre.transform(Xv[tr][iv]), alpha=a), t[tr][iv], e[tr][iv])
                      for _, iv in inner]
            s = float(np.mean(scores))
            if best is None or s > best[1]:
                best = (a, s)
        oof[va] = m.predict(Xv_, alpha=best[0])
    log("coxnet(l1=0.5)", oof)

    # --- RSF
    imp = SimpleImputer(strategy="median")
    oof = np.zeros(len(t))
    for tr, va in folds:
        Xt = imp.fit_transform(Xv[tr])
        m = RandomSurvivalForest(n_estimators=500, min_samples_leaf=15, max_features="sqrt",
                                 n_jobs=-1, random_state=SEED)
        m.fit(Xt, ysurv[tr])
        oof[va] = m.predict(imp.transform(Xv[va]))
    log("rsf(500,leaf15)", oof)

    # --- GBSA variants
    for name, kw in [("gbsa_150_d2", dict(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.7)),
                     ("gbsa_250_d2_lr03", dict(n_estimators=250, learning_rate=0.03, max_depth=2, subsample=0.6)),
                     ("gbsa_200_d1", dict(n_estimators=200, learning_rate=0.05, max_depth=1, subsample=0.7))]:
        imp = SimpleImputer(strategy="median")
        oof = np.zeros(len(t))
        for tr, va in folds:
            Xt = imp.fit_transform(Xv[tr])
            m = GradientBoostingSurvivalAnalysis(random_state=SEED, **kw)
            m.fit(Xt, ysurv[tr])
            oof[va] = m.predict(imp.transform(Xv[va]))
        log(name, oof)

    # --- blend with round-3 OOFs (same folds/seed/design)
    prev = pd.read_csv(OUT / "exp_v3_models_oof.csv").set_index("USUBJID")
    prev = prev.reindex(X.index)
    for c in ["xgb_cox", "xgb_aft", "cat_aft_normal", "lgbm_ipcw_mean"]:
        if c in prev.columns:
            oofs[c] = prev[c].to_numpy()
    rk = lambda a: rankdata(a) / len(a)
    z = lambda a: (a - a.mean()) / (a.std() + 1e-12)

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
