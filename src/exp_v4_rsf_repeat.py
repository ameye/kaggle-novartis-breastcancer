"""Repeated-CV (5 seeds x 5 folds) for the sksurv additions (RSF, Coxnet) and their blend
with the round-3 XGB/CatBoost per-seed OOFs (loaded from exp_v3_oof_seeds.npz, same folds).
"""
from __future__ import annotations

import time
import warnings

import numpy as np

from common import OUT, SEEDS, blend_per_seed, repeated_oof, seed_scores
from design_v3 import build_design_v3
from models import coxnet_fit, rsf_fit

warnings.filterwarnings("ignore")


def main():
    t0 = time.time()
    X, y, Xte, info = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)

    store = np.load(OUT / "exp_v3_oof_seeds.npz")
    prev = {k: store[k] for k in ["xgb_cox", "xgb_aft", "cat_aft"]}
    proxy = store["proxy"]

    def repeated(fn, name):
        prev[name] = repeated_oof(fn, Xv, t, e, SEEDS)
        full, prox = seed_scores(prev[name], t, e, proxy)
        print(f"{name:14s} full {np.mean(full):.4f}±{np.std(full):.4f} | proxy {np.mean(prox):.4f}±{np.std(prox):.4f} "
              f"[{time.time()-t0:5.1f}s]", flush=True)

    repeated(rsf_fit, "rsf")
    repeated(coxnet_fit, "coxnet")

    def blend_eval(names, kind="z"):
        full, prox = seed_scores(blend_per_seed(prev, names, kind), t, e, proxy)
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
