"""Round 10 — external-cohort pretraining: GBSG2 (breast-RCT) trial signal transfer.

The only public breast *trial* cohort is the German Breast Cancer Study Group 2 (sksurv
``load_gbsg2``): 686 patients, recurrence-free survival in days, 8 clinical features. Our train is
100% observational (STUDYTYPE=2); the leader's edge is the unobservable trial side. Hypothesis:
a Cox model pretrained on GBSG2 trial data — pooled with Novartis on an aligned clinical core —
carries trial-stratum signal that lifts the trial-proxy slice.

Aligned canonical core (columns present, semantically matched, in BOTH cohorts):
    grade    GBSG2 tgrade {I,II,III} -> 1,2,3   |  Novartis HISTGRAD (1-4; 99->NaN)
    ER       GBSG2 estrec (fmol/l) -> >0        |  Novartis RECSTATUS1 (0/1)
    PR       GBSG2 progrec (fmol/l) -> >0       |  Novartis RECSTATUS2 (0/1)
    menostat GBSG2 {Pre,Post} -> 1,2            |  Novartis MENOSTAT {1,2}
    age      GBSG2 age (years)                  |  Novartis AGEGROUP {1..5} -> midpoint guess

Assumptions flagged: (a) Novartis MENOSTAT 1=pre/2=post (standard convention); (b) AGEGROUP
midpoints {1:40,2:45,3:55,4:65,5:75}. Both are direction/scale guesses, not exact mappings.

Screens (seed-42, Coxnet on the core, leak-safe 5-fold OOF):
  A. cold    — Coxnet on Novartis core only.
  B. pooled  — Coxnet on GBSG2 + Novartis (per-fold train = GBSG2 all + Novartis train folds).
Report full + trial-proxy C for each, then blend-check the pooled model against the tuned 5-model
blend.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sksurv.datasets import load_gbsg2  # noqa: E402

from common import rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from models import coxnet_fit  # noqa: E402

SEED = 42
AGE_MID = {1: 40.0, 2: 45.0, 3: 55.0, 4: 65.0, 5: 75.0}


def gbsg2_core():
    Xg, yg = load_gbsg2()
    g = {}
    g["grade"] = Xg["tgrade"].map({"I": 1, "II": 2, "III": 3}).astype(float)
    g["ER"] = (Xg["estrec"] > 0).astype(float)
    g["PR"] = (Xg["progrec"] > 0).astype(float)
    g["menostat"] = Xg["menostat"].map({"Pre": 1, "Post": 2}).astype(float)
    g["age"] = Xg["age"].astype(float)
    g = pd.DataFrame(g)
    t = yg["time"].astype(float)
    e = yg["cens"].astype(bool).astype(int)  # 299 events / 686 -> cens flag marks the event
    return g, t, e


def novartis_core(index):
    tr = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False).set_index("USUBJID").loc[index]
    c = {}
    c["grade"] = tr["HISTGRAD"].replace(99, np.nan).astype(float)
    c["ER"] = tr["RECSTATUS1"].astype(float)
    c["PR"] = tr["RECSTATUS2"].astype(float)
    c["menostat"] = tr["MENOSTAT"].astype(float)
    c["age"] = tr["AGEGROUP"].map(AGE_MID).astype(float)
    return pd.DataFrame(c, index=index)


def cidx(v, t, e, proxy):
    return _c_index_one(v, t, e), _c_index_one(v[proxy], t[proxy], e[proxy])


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    proxy = trial_proxy_mask(X.index)
    folds = make_folds(t, e, 5, SEED)

    core = novartis_core(X.index)
    gcore, gt, ge = gbsg2_core()
    print(f"novartis core {core.shape}, gbsg2 core {gcore.shape} (events {int(ge.sum())})")
    cols = list(core.columns)
    C = core.to_numpy(float)
    G = gcore[cols].to_numpy(float)

    # ---- A. cold Coxnet on Novartis core
    cold = np.zeros(len(t))
    for tr, va in folds:
        cold[va] = coxnet_fit(C[tr], t[tr], e[tr], C[va])
    fc, pc = cidx(cold, t, e, proxy)
    print(f"cold core Coxnet   full {fc:.4f} proxy {pc:.4f}")

    # ---- B. pooled: GBSG2 all + Novartis train folds
    pooled = np.zeros(len(t))
    for tr, va in folds:
        Xtr = np.vstack([G, C[tr]])
        ttr = np.concatenate([gt, t[tr]])
        etr = np.concatenate([ge, e[tr]])
        pooled[va] = coxnet_fit(Xtr, ttr, etr, C[va])
    fp, pp = cidx(pooled, t, e, proxy)
    print(f"pooled core Coxnet full {fp:.4f} proxy {pp:.4f}  (delta {fp - fc:+.4f} / {pp - pc:+.4f})")

    # ---- blend check: add pooled core as 6th member of the tuned 5-model blend
    z = np.load(ROOT / "reports" / "models" / "exp_v5_mlp_blend42.npz")
    base = ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]
    b5 = np.mean([rank01(z[k]) for k in base], axis=0)
    fb5, pb5 = cidx(b5, t, e, proxy)
    b6 = np.mean([rank01(z[k]) for k in base] + [rank01(pooled)], axis=0)
    f6, p6 = cidx(b6, t, e, proxy)
    print(f"5-model blend      full {fb5:.4f} proxy {pb5:.4f}")
    print(f"blend+pooled-core  full {f6:.4f} proxy {p6:.4f}  (delta {f6 - fb5:+.4f} / {p6 - pb5:+.4f})")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v10_pretrain.npz",
                        cold=cold, pooled=pooled, proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
