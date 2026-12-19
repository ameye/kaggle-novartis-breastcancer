"""Repeated-CV (5 seeds x 5 folds) for the sksurv additions (RSF, Coxnet) and their blend
with the round-3 XGB/CatBoost per-seed OOFs (loaded from exp_v3_oof_seeds.npz, same folds).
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
from sksurv.ensemble import RandomSurvivalForest  # noqa: E402
from sksurv.linear_model import CoxnetSurvivalAnalysis  # noqa: E402
from sksurv.util import Surv  # noqa: E402

OUT = ROOT / "reports" / "models"
SEEDS = [42, 7, 2025, 101, 314]


def main():
    t0 = time.time()
    X, y, Xte, info = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)
    ysurv = Surv.from_arrays(e.astype(bool), t)

    store = np.load(OUT / "exp_v3_oof_seeds.npz")
    prev = {k: store[k] for k in ["xgb_cox", "xgb_aft", "cat_aft"]}
    proxy = store["proxy"]

    def repeated(fn, name):
        per = []
        for seed in SEEDS:
            folds = make_folds(t, e, 5, seed)
            oof = np.zeros(len(t))
            for tr, va in folds:
                oof[va] = fn(Xv[tr], t[tr], e[tr], Xv[va])
            per.append(oof)
        prev[name] = np.array(per)
        full = [_c_index_one(v, t, e) for v in per]
        prox = [_c_index_one(v[proxy], t[proxy], e[proxy]) for v in per]
        print(f"{name:14s} full {np.mean(full):.4f}±{np.std(full):.4f} | proxy {np.mean(prox):.4f}±{np.std(prox):.4f} "
              f"[{time.time()-t0:5.1f}s]", flush=True)

    def rsf_fit(Xtr, ttr, etr, Xva):
        imp = SimpleImputer(strategy="median").fit(Xtr)
        m = RandomSurvivalForest(n_estimators=500, min_samples_leaf=15, max_features="sqrt",
                                 n_jobs=-1, random_state=42)
        m.fit(imp.transform(Xtr), Surv.from_arrays(etr.astype(bool), ttr))
        return m.predict(imp.transform(Xva))

    def coxnet_fit(Xtr, ttr, etr, Xva):
        pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        Xt = pre.fit_transform(Xtr)
        m = CoxnetSurvivalAnalysis(l1_ratio=0.5, n_alphas=30, alpha_min_ratio=0.02, max_iter=100000)
        m.fit(Xt, Surv.from_arrays(etr.astype(bool), ttr))
        inner = make_folds(ttr, etr, 3, 42)
        best = None
        for a in m.alphas_:
            scores = [_c_index_one(m.predict(pre.transform(Xtr[iv]), alpha=a), ttr[iv], etr[iv]) for _, iv in inner]
            s = float(np.mean(scores))
            if best is None or s > best[1]:
                best = (a, s)
        return m.predict(pre.transform(Xva), alpha=best[0])

    repeated(rsf_fit, "rsf")
    repeated(coxnet_fit, "coxnet")

    z = lambda a: (a - a.mean()) / (a.std() + 1e-12)
    rk = lambda a: rankdata(a) / len(a)

    def blend_eval(names, kind="z"):
        per = []
        for s in range(len(SEEDS)):
            f = z if kind == "z" else rk
            per.append(np.mean([f(prev[n][s]) for n in names], axis=0))
        full = [_c_index_one(v, t, e) for v in per]
        prox = [_c_index_one(v[proxy], t[proxy], e[proxy]) for v in per]
        print(f"blend({'+'.join(names)}, {kind}) full {np.mean(full):.4f}±{np.std(full):.4f} "
              f"| proxy {np.mean(prox):.4f}±{np.std(prox):.4f}", flush=True)
        return np.mean(full)

    base = ["xgb_cox", "xgb_aft", "cat_aft"]
    for extra in [["rsf"], ["coxnet"], ["rsf", "coxnet"]]:
        for kind in ["z", "rank"]:
            blend_eval(base + extra, kind)

    np.savez_compressed(OUT / "exp_v4_oof_seeds.npz",
                        rsf=prev["rsf"], coxnet=prev["coxnet"], proxy=proxy)
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
