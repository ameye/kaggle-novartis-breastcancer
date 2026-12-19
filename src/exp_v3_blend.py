"""Repeated-CV (5 seeds x 5 folds) evaluation of the finalist models and blends.

Models: XGB-Cox, XGB-AFT (both tuned on full_v3 design), CatBoost SurvivalAft (interval labels).
Blend candidates: rank-average and z-score average; equal and weighted.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from exp_v3_models import xgb_cox, xgb_aft  # noqa: E402

try:
    from catboost import CatBoostRegressor
    HAVE_CAT = True
except Exception:
    HAVE_CAT = False

OUT = ROOT / "reports" / "models"
SEEDS = [42, 7, 2025, 101, 314]


def cat_aft(Xtr, ttr, etr, Xva, iters=300):
    yy = np.column_stack([ttr, np.where(etr == 1, ttr, -1.0)])
    m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=iters, depth=4,
                          learning_rate=0.05, l2_leaf_reg=8.0, random_seed=42, thread_count=3, verbose=0)
    m.fit(Xtr, yy)
    return -m.predict(Xva)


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

    store = {}  # model -> (n_seeds, n)
    rows = []

    def log(name, per_seed):
        full = [_c_index_one(v, t, e) for v in per_seed]
        prox = [_c_index_one(v[proxy], t[proxy], e[proxy]) for v in per_seed]
        rows.append({"model": name, "full_mean": round(float(np.mean(full)), 4),
                     "full_sd": round(float(np.std(full)), 4),
                     "proxy_mean": round(float(np.mean(prox)), 4),
                     "proxy_sd": round(float(np.std(prox)), 4),
                     "seeds_full": ",".join(f"{x:.4f}" for x in full)})
        print(f"{name:34s} full {np.mean(full):.4f}±{np.std(full):.4f} | proxy {np.mean(prox):.4f}±{np.std(prox):.4f}",
              flush=True)

    models = {"xgb_cox": xgb_cox, "xgb_aft": xgb_aft}
    if HAVE_CAT:
        models["cat_aft"] = lambda a, b, c, d: cat_aft(a, b, c, d)
    for name, fn in models.items():
        per_seed = []
        for seed in SEEDS:
            folds = make_folds(t, e, 5, seed)
            oof = np.zeros(len(t))
            for trn, va in folds:
                oof[va] = fn(Xv[trn], t[trn], e[trn], Xv[va])
            per_seed.append(oof)
        store[name] = np.array(per_seed)
        log(name, per_seed)
        print(f"   [{time.time()-t0:6.1f}s]", flush=True)

    rk = lambda a: rankdata(a) / len(a)

    def z(a):
        return (a - a.mean()) / (a.std() + 1e-12)

    def blend(weights, kind="rank"):
        per_seed = []
        for s in range(len(SEEDS)):
            parts = []
            for k, w in weights.items():
                v = store[k][s]
                parts.append((rk(v) if kind == "rank" else z(v)) * w)
            per_seed.append(np.sum(parts, axis=0))
        return np.array(per_seed)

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
