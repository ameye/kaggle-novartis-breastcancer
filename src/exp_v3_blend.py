"""Repeated-CV (5 seeds x 5 folds) evaluation of the finalist models and blends.

Models: XGB-Cox, XGB-AFT (both tuned on full_v3 design), CatBoost SurvivalAft (interval labels).
Blend candidates: rank-average and z-score average; equal and weighted.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from common import OUT, SEEDS, blend_per_seed, repeated_oof, seed_scores, trial_proxy_mask
from design_v3 import build_design_v3
from models import cat_aft, xgb_aft, xgb_cox

warnings.filterwarnings("ignore")

try:
    import catboost  # noqa: F401
    HAVE_CAT = True
except Exception:
    HAVE_CAT = False


def main():
    t0 = time.time()
    X, y, Xte, info = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)
    proxy = trial_proxy_mask(X.index)

    store = {}  # model -> (n_seeds, n)
    rows = []

    def log(name, per_seed):
        full, prox = seed_scores(per_seed, t, e, proxy)
        rows.append({"model": name, "full_mean": round(float(np.mean(full)), 4),
                     "full_sd": round(float(np.std(full)), 4),
                     "proxy_mean": round(float(np.mean(prox)), 4),
                     "proxy_sd": round(float(np.std(prox)), 4),
                     "seeds_full": ",".join(f"{x:.4f}" for x in full)})
        print(f"{name:34s} full {np.mean(full):.4f}±{np.std(full):.4f} | proxy {np.mean(prox):.4f}±{np.std(prox):.4f}",
              flush=True)

    models = {"xgb_cox": xgb_cox, "xgb_aft": xgb_aft}
    if HAVE_CAT:
        models["cat_aft"] = cat_aft
    for name, fn in models.items():
        store[name] = repeated_oof(fn, Xv, t, e, SEEDS)
        log(name, store[name])
        print(f"   [{time.time()-t0:6.1f}s]", flush=True)

    blend = lambda weights, kind="rank": blend_per_seed(store, weights, kind)

    combos = {
        "blend_cox+aft_rank_eq": ({"xgb_cox": 0.5, "xgb_aft": 0.5}, "rank"),
        "blend_cox+aft_zs_eq": ({"xgb_cox": 0.5, "xgb_aft": 0.5}, "zs"),
    }
    if HAVE_CAT:
        combos.update({
            "blend_cox+aft+cat_rank_eq": ({"xgb_cox": 1/3, "xgb_aft": 1/3, "cat_aft": 1/3}, "rank"),
            "blend_cox+aft+cat_zs_eq": ({"xgb_cox": 1/3, "xgb_aft": 1/3, "cat_aft": 1/3}, "zs"),
            "blend_aft60_cox20_cat20": ({"xgb_aft": 0.6, "xgb_cox": 0.2, "cat_aft": 0.2}, "rank"),
            "blend_aft50_cox25_cat25": ({"xgb_aft": 0.5, "xgb_cox": 0.25, "cat_aft": 0.25}, "rank"),
            "blend_aft70_cox15_cat15": ({"xgb_aft": 0.7, "xgb_cox": 0.15, "cat_aft": 0.15}, "rank"),
        })
    for name, (w, kind) in combos.items():
        log(name, blend(w, kind))

    np.savez_compressed(OUT / "exp_v3_oof_seeds.npz", **{k: v for k, v in store.items()}, t=t, e=e, proxy=proxy)
    res = pd.DataFrame(rows).sort_values("full_mean", ascending=False)
    res.to_csv(OUT / "exp_v3_blend.csv", index=False)
    print(res.to_string(index=False))
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
