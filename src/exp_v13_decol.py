"""Round 13 — de-collinearity: prune redundant design columns and screen the effect.

Round 12 found 291 pairs with |r|>0.90 (many perfect r=±1.0) and VIF ~1e12 on 6 features. Perfectly
collinear columns add no signal but destabilise the linear members (Coxnet, panel) and waste tree
splits. Here we drop all-but-one from each perfectly-redundant group (|r| > 0.999) and screen the
6-model blend on the pruned vs full design, seed 42 first, 5-seed repeat if it survives the gate.

Pruning is pure column-drop (no target use) -> leak-safe. Gate: keep only if full CV improves
without degrading the trial-proxy slice.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sklearn.impute import SimpleImputer  # noqa: E402

import models  # noqa: E402
from common import rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

SEED = 42
THR = 0.999


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


def prune_keep(Xim, thr=THR):
    """Indices to keep — one representative per perfectly-collinear group (union-find)."""
    C = np.corrcoef(Xim.T)
    np.fill_diagonal(C, 0.0)
    adj = np.abs(C) > thr
    n = C.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    rep = {}
    for i in range(n):
        r = find(i)
        rep.setdefault(r, i)
    return sorted(rep.values())


def cidx(v, t, e, proxy):
    return _c_index_one(v, t, e), _c_index_one(v[proxy], t[proxy], e[proxy])


def run_oof(Xv, t, e, folds):
    """6-model seed-42 OOF: 5 tuned + panel Coxnet on the raw clinical core."""
    fitters = {
        "xgb_cox": lambda A, tt, ee, B: models.xgb_cox(A, tt, ee, B, **P("xgb_cox")),
        "xgb_aft": lambda A, tt, ee, B: models.xgb_aft(A, tt, ee, B, **P("xgb_aft")),
        "cat_aft": lambda A, tt, ee, B: models.cat_aft(A, tt, ee, B, **P("cat_aft")),
        "rsf": lambda A, tt, ee, B: models.rsf_fit(A, tt, ee, B, **P("rsf")),
        "coxnet": lambda A, tt, ee, B: models.coxnet_fit(A, tt, ee, B, **P("coxnet")),
    }
    oof = {k: np.zeros(len(t)) for k in fitters}
    for k, fn in fitters.items():
        for tr, va in folds:
            oof[k][va] = fn(Xv[tr], t[tr], e[tr], Xv[va])
    return oof


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    proxy = trial_proxy_mask(X.index)
    folds = make_folds(t, e, 5, SEED)
    names = list(X.columns)
    Xv = X.to_numpy(float)

    # ---- pruning
    Xim = SimpleImputer(strategy="median").fit_transform(Xv)
    keep = prune_keep(Xim)
    drop = [names[i] for i in range(len(names)) if i not in keep]
    print(f"design {Xv.shape} -> keep {len(keep)}, drop {len(drop)} perfectly-collinear columns")
    print("dropped groups (first 40):", ", ".join(drop[:40]))

    # ---- panel (raw clinical core) is unaffected by pruning; build it for the blend
    from exp_v11_panel import build_panel
    panel = build_panel(X.index)[["grade", "ER", "PR", "menostat", "age"]].to_numpy(float)
    panel_oof = np.zeros(len(t))
    for tr, va in folds:
        panel_oof[va] = models.coxnet_fit(panel[tr], t[tr], e[tr], panel[va],
                                          l1_ratio=P("coxnet")["l1_ratio"],
                                          alpha_min_ratio=P("coxnet")["alpha_min_ratio"])

    # ---- full design OOF
    oof_full = run_oof(Xv, t, e, folds)
    # ---- pruned design OOF
    Xp = Xv[:, keep]
    oof_pruned = run_oof(Xp, t, e, folds)

    def blend(oof, extra):
        b = np.mean([rank01(v) for v in oof.values()] + [rank01(extra)], axis=0)
        return cidx(b, t, e, proxy)

    ff, fp = blend(oof_full, panel_oof)
    pf, pp = blend(oof_pruned, panel_oof)
    print(f"6-model blend FULL design    full {ff:.4f} proxy {fp:.4f}")
    print(f"6-model blend PRUNED design  full {pf:.4f} proxy {pp:.4f}  (delta {pf - ff:+.4f} / {pp - fp:+.4f})")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v13_decol.npz",
                        keep=np.array(keep), drop=np.array(drop), proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
