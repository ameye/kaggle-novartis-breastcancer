"""Round 14 repeat — 5-seed confirmation of the trajectory features.

Seed-42: +trajectory gave full -0.0002 / proxy +0.0022. Confirm across 5 seeds whether the proxy
gain is real (reuse the saved 5-seed tuned base OOFs; only the augmented design is re-fit).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import models  # noqa: E402
from common import SEEDS, rank01  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from exp_v11_panel import build_panel  # noqa: E402
from exp_v14_traj import trajectory_features  # noqa: E402


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


FIT = {
    "xgb_cox": lambda A, tt, ee, B: models.xgb_cox(A, tt, ee, B, **P("xgb_cox")),
    "xgb_aft": lambda A, tt, ee, B: models.xgb_aft(A, tt, ee, B, **P("xgb_aft")),
    "cat_aft": lambda A, tt, ee, B: models.cat_aft(A, tt, ee, B, **P("cat_aft")),
    "rsf": lambda A, tt, ee, B: models.rsf_fit(A, tt, ee, B, **P("rsf")),
    "coxnet": lambda A, tt, ee, B: models.coxnet_fit(A, tt, ee, B, **P("coxnet")),
}


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    z = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")
    proxy = z["proxy"]
    base = [f"tuned_{k}" for k in ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]]

    Xv = X.to_numpy(float)
    Xa = np.hstack([Xv, trajectory_features(X.index).to_numpy(float)])
    panel = build_panel(X.index)[["grade", "ER", "PR", "menostat", "age"]].to_numpy(float)

    aug = {k: np.zeros((len(SEEDS), len(t))) for k in FIT}
    panel_oof = np.zeros((len(SEEDS), len(t)))
    for si, seed in enumerate(SEEDS):
        folds = make_folds(t, e, 5, seed)
        for k, fn in FIT.items():
            for tr, va in folds:
                aug[k][si, va] = fn(Xa[tr], t[tr], e[tr], Xa[va])
        for tr, va in folds:
            panel_oof[si, va] = models.coxnet_fit(panel[tr], t[tr], e[tr], panel[va],
                                                  l1_ratio=P("coxnet")["l1_ratio"],
                                                  alpha_min_ratio=P("coxnet")["alpha_min_ratio"])
        print(f"seed {seed} done {time.time()-t0:.0f}s", flush=True)

    def blend6(store, s):
        return np.mean([rank01(store[k][s]) for k in store] + [rank01(panel_oof[s])], axis=0)

    fb = np.array([_c_index_one(blend6({k[6:]: z[k] for k in base}, s), t, e) for s in range(len(SEEDS))])
    pb = np.array([_c_index_one(blend6({k[6:]: z[k] for k in base}, s)[proxy], t[proxy], e[proxy])
                   for s in range(len(SEEDS))])
    fa = np.array([_c_index_one(blend6(aug, s), t, e) for s in range(len(SEEDS))])
    pa = np.array([_c_index_one(blend6(aug, s)[proxy], t[proxy], e[proxy]) for s in range(len(SEEDS))])

    print(f"BASE 6-model  full {fb.mean():.4f}±{fb.std():.4f}  proxy {pb.mean():.4f}±{pb.std():.4f}")
    print(f"AUG  6-model  full {fa.mean():.4f}±{fa.std():.4f}  proxy {pa.mean():.4f}±{pa.std():.4f}")
    print(f"paired deltas  full {(fa-fb).mean():+.4f}  proxy {(pa-pb).mean():+.4f}")
    for s, seed in enumerate(SEEDS):
        print(f"  seed {seed}: full {fa[s]-fb[s]:+.4f}  proxy {pa[s]-pb[s]:+.4f}")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v14_repeat.npz", proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
