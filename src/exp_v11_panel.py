"""Round 11 — compact clinical-panel blend member: panel sweep.

Round 10 found a compact-clinical Coxnet (grade/ER/PR/menostat/age) lifts the tuned 5-model blend
by +0.005 full / +0.004 proxy, consistently across 5 seeds — the gain is model DIVERSITY (a pure
clinical view orthogonal to the longitudinal-heavy trees), not external data (GBSG2 pooling added
nothing). This script sweeps richer clinical panels and a second model family to maximise the lift.

Panels (baseline clinical only; no target usage; leak-safe OOF):
  P5    grade, ER, PR, menostat, age
  P8    + HER2, STAGEINIT, STAGEBSL
  Pfull + THERAPY1/2, MET_n_sites, de_novo_stage4, ECOG_first, PM_any_prior

Models: Coxnet (fast linear) on every panel; XGB-Cox on the best panel.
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

from common import SEEDS, rank01  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from models import coxnet_fit, xgb_cox  # noqa: E402

SENT = {"HISTGRAD": [99], "STAGEINIT": [97, 98, 99], "STAGEBSL": [97, 98, 99]}


def build_panel(index):
    tr = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False).set_index("USUBJID").loc[index]
    p = {}
    p["grade"] = tr["HISTGRAD"].astype(float)
    p["ER"] = tr["RECSTATUS1"].astype(float)
    p["PR"] = tr["RECSTATUS2"].astype(float)
    p["menostat"] = tr["MENOSTAT"].astype(float)
    p["age"] = tr["AGEGROUP"].astype(float)
    p["HER2"] = tr["RECSTATUS3"].astype(float)
    p["stage_init"] = tr["STAGEINIT"].astype(float)
    p["stage_bsl"] = tr["STAGEBSL"].astype(float)
    p["therapy1"] = tr["THERAPY1"].astype(float)
    p["therapy2"] = tr["THERAPY2"].astype(float)
    met = [f"METALOC{i}" for i in range(1, 7)]
    p["MET_n_sites"] = tr[met].fillna(0).sum(axis=1)
    p["de_novo_stage4"] = ((tr["STAGEINIT"] == 8) & (tr["STAGEINITDAY"] > -90)).astype(float)
    ecog = pd.read_csv(ROOT / "data" / "train" / "ECOG.csv").sort_values(["USUBJID", "ECOGDAY"])
    p["ECOG_first"] = ecog.groupby("USUBJID")["ECOG"].first().reindex(index)
    pm = pd.read_csv(ROOT / "data" / "train" / "PriorMED.csv", low_memory=False)
    p["PM_any_prior"] = pd.Series(index.isin(pm["USUBJID"].unique()), index=index).astype(float)
    p = pd.DataFrame(p, index=index)
    p["grade"] = p["grade"].replace(99, np.nan)
    p["stage_init"] = p["stage_init"].replace([97, 98, 99], np.nan)
    p["stage_bsl"] = p["stage_bsl"].replace([97, 98, 99], np.nan)
    return p


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    proxy = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")["proxy"]
    z = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")
    base = [f"tuned_{k}" for k in ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]]

    panel = build_panel(X.index)
    variants = {
        "P5": ["grade", "ER", "PR", "menostat", "age"],
        "P8": ["grade", "ER", "PR", "menostat", "age", "HER2", "stage_init", "stage_bsl"],
        "Pfull": list(panel.columns),
    }

    def oof5(fit, cols):
        C = panel[cols].to_numpy(float)
        out = np.zeros((len(SEEDS), len(t)))
        for si, seed in enumerate(SEEDS):
            for tr, va in make_folds(t, e, 5, seed):
                out[si, va] = fit(C[tr], t[tr], e[tr], C[va])
        return out

    def blend_report(name, extra):
        b = np.array([np.mean([rank01(z[k][s]) for k in base] + [rank01(extra[s])], axis=0)
                      for s in range(len(SEEDS))])
        f = np.array([_c_index_one(b[s], t, e) for s in range(len(SEEDS))])
        p = np.array([_c_index_one(b[s][proxy], t[proxy], e[proxy]) for s in range(len(SEEDS))])
        print(f"{name:24s} full {f.mean():.4f}±{f.std():.4f}  proxy {p.mean():.4f}±{p.std():.4f}")

    for name, cols in variants.items():
        extra = oof5(coxnet_fit, cols)
        print(f"panel {name} ({len(cols)} cols) solo full "
              f"{np.mean([_c_index_one(extra[s], t, e) for s in range(len(SEEDS))]):.4f}")
        blend_report(f"blend+coxnet({name})", extra)

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v11_panel.npz", proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
