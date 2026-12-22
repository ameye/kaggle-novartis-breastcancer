"""Round 17 — discrete-time hazard CatBoost member (from leaderboard #1).

Expand each patient into per-interval rows (8 intervals since the Day-99 landmark), each with a
``horizon`` feature, and fit a CatBoostClassifier on "progressed in this interval" vs not. Convert
per-interval hazards to a survival curve and rank by -weighted-survival. A genuinely new paradigm
vs our Cox/AFT/RSF/Coxnet family. Screen as an additional blend member (seed 42, then 5-seed if it
adds diversity).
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
from common import rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

SEED = 42
EDGES = np.array([0.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0, 1825.0, np.inf])
W_IV = np.array([1.2, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.5])


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


def disc_haz_predict(Xtr, Ttr, Etr, Xva, configs=((11, 4, 15.0), (47, 3, 18.0))):
    """Fit discrete-hazard classifiers on the train rows; return rank-averaged risk for Xva."""
    from catboost import CatBoostClassifier
    days_tr = np.asarray(Ttr, float) - 99.0
    person, iv = np.where(days_tr[:, None] > EDGES[:-1])
    y = ((days_tr[person] <= EDGES[iv + 1]) & (np.asarray(Etr, int)[person] == 1)).astype(int)
    Xp = np.column_stack([np.asarray(Xtr, float)[person], iv.astype(float)])
    K = len(EDGES) - 1
    Xpp = np.vstack([np.column_stack([np.asarray(Xva, float), np.full(len(Xva), k, float)]) for k in range(K)])
    acc = np.zeros(len(Xva), float)
    for sd, dp, l2 in configs:
        m = CatBoostClassifier(iterations=320, depth=dp, learning_rate=0.035, l2_leaf_reg=l2,
                               random_seed=sd, thread_count=4, verbose=False, allow_writing_files=False)
        m.fit(Xp, y)
        h = m.predict_proba(Xpp)[:, 1].reshape(K, len(Xva))
        S = np.cumprod(1.0 - np.clip(h, 1e-6, 1.0 - 1e-6), axis=0)
        acc += rank01(-np.sum(W_IV[:, None] * S, axis=0)) / len(configs)
    return acc


def cidx(v, t, e, proxy):
    return _c_index_one(v, t, e), _c_index_one(v[proxy], t[proxy], e[proxy])


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    proxy = trial_proxy_mask(X.index)
    folds = make_folds(t, e, 5, SEED)
    Xv = X.to_numpy(float)

    # 5 tuned OOFs (reuse) + panel + disc-haz
    z = np.load(ROOT / "reports" / "models" / "exp_v5_mlp_blend42.npz")
    base = ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]
    oof5 = {k: z[k] for k in base}

    from exp_v11_panel import build_panel
    panel = build_panel(X.index)[["grade", "ER", "PR", "menostat", "age"]].to_numpy(float)
    panel_oof = np.zeros(len(t))
    for tr, va in folds:
        panel_oof[va] = models.coxnet_fit(panel[tr], t[tr], e[tr], panel[va],
                                          l1_ratio=P("coxnet")["l1_ratio"],
                                          alpha_min_ratio=P("coxnet")["alpha_min_ratio"])

    dh = np.zeros(len(t))
    for tr, va in folds:
        dh[va] = disc_haz_predict(Xv[tr], t[tr], e[tr], Xv[va])
    print(f"disc-haz standalone full {_c_index_one(dh, t, e):.4f} proxy {_c_index_one(dh[proxy], t[proxy], e[proxy]):.4f} [{time.time()-t0:.0f}s]")

    b5 = np.mean([rank01(oof5[k]) for k in base], axis=0)
    b6 = np.mean([rank01(oof5[k]) for k in base] + [rank01(panel_oof)], axis=0)
    b7 = np.mean([rank01(oof5[k]) for k in base] + [rank01(panel_oof), rank01(dh)], axis=0)
    print(f"5-model         full {_c_index_one(b5, t, e):.4f} proxy {_c_index_one(b5[proxy], t[proxy], e[proxy]):.4f}")
    print(f"6-model (+panel)full {_c_index_one(b6, t, e):.4f} proxy {_c_index_one(b6[proxy], t[proxy], e[proxy]):.4f}")
    print(f"7-model (+disc)  full {_c_index_one(b7, t, e):.4f} proxy {_c_index_one(b7[proxy], t[proxy], e[proxy]):.4f}")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v17_discz.npz", disc_haz=dh, proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
