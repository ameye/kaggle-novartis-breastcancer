"""Round 10 repeat — 5-seed confirmation of the compact-clinical-core blend member.

Seed-42 suggested adding a compact-clinical Coxnet (grade/ER/PR/menostat/age only) lifts the tuned
5-model blend by +0.0056 full / +0.0044 proxy — but the GBSG2-pooled vs cold core were near-identical,
so the gain is from the compact *view*, not the external data. Confirm across the 5 seeds whether the
core model (cold and GBSG2-pooled) really lifts the blend, using the saved 5-seed tuned OOFs.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import SEEDS, rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from models import coxnet_fit  # noqa: E402

from exp_v10_pretrain import gbsg2_core, novartis_core  # noqa: E402


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    proxy = trial_proxy_mask(X.index)

    z = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")
    base = [f"tuned_{k}" for k in ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]]

    core = novartis_core(X.index)
    gcore, gt, ge = gbsg2_core()
    cols = list(core.columns)
    C = core.to_numpy(float)
    G = gcore[cols].to_numpy(float)

    def cidx(v):
        return _c_index_one(v, t, e), _c_index_one(v[proxy], t[proxy], e[proxy])

    # sanity: reproduce the known tuned 5-seed blend (0.6331 / 0.6225)
    b5 = np.array([np.mean([rank01(z[k][s]) for k in base], axis=0) for s in range(len(SEEDS))])
    f5 = [_c_index_one(b5[s], t, e) for s in range(len(SEEDS))]
    p5 = [_c_index_one(b5[s][proxy], t[proxy], e[proxy]) for s in range(len(SEEDS))]
    print(f"5-model (check)   full {np.mean(f5):.4f}±{np.std(f5):.4f}  proxy {np.mean(p5):.4f}±{np.std(p5):.4f}")

    cold = np.zeros((len(SEEDS), len(t)))
    pooled = np.zeros((len(SEEDS), len(t)))
    for si, seed in enumerate(SEEDS):
        folds = make_folds(t, e, 5, seed)
        c_o = np.zeros(len(t))
        p_o = np.zeros(len(t))
        for tr, va in folds:
            c_o[va] = coxnet_fit(C[tr], t[tr], e[tr], C[va])
            Xtr = np.vstack([G, C[tr]])
            p_o[va] = coxnet_fit(Xtr, np.concatenate([gt, t[tr]]), np.concatenate([ge, e[tr]]), C[va])
        cold[si] = c_o
        pooled[si] = p_o
    print(f"core cold   full {np.mean([_c_index_one(cold[s],t,e) for s in range(len(SEEDS))]):.4f}  "
          f"pooled {np.mean([_c_index_one(pooled[s],t,e) for s in range(len(SEEDS))]):.4f}")

    def report(name, extra):
        b = np.array([np.mean([rank01(z[k][s]) for k in base] + [rank01(extra[s])], axis=0)
                      for s in range(len(SEEDS))])
        f = np.mean([_c_index_one(b[s], t, e) for s in range(len(SEEDS))])
        p = np.mean([_c_index_one(b[s][proxy], t[proxy], e[proxy]) for s in range(len(SEEDS))])
        sf = np.std([_c_index_one(b[s], t, e) for s in range(len(SEEDS))])
        sp = np.std([_c_index_one(b[s][proxy], t[proxy], e[proxy]) for s in range(len(SEEDS))])
        print(f"{name:20s} full {f:.4f}±{sf:.4f}  proxy {p:.4f}±{sp:.4f}")

    report("blend+cold-core", cold)
    report("blend+pooled-core", pooled)

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v10_repeat.npz",
                        cold=cold, pooled=pooled, proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
