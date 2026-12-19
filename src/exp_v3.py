"""Round 3: repeated-CV harness + design ablations (Phase 1-2 of the method note).

Metrics logged for every experiment:
  - full pooled OOF Harrell's C (mean ± SD across 5 seeds, each 5-fold)
  - trial-proxy OOF Harrell's C on META==1 & baseline ECOG<=1 & complete receptor records
    (QRS/PR features are dropped from the design globally, so the slice is also masked)
"""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd

from common import OUT, SEEDS, repeated_oof, seed_scores, trial_proxy_mask
from design_v3 import build_design_v3
from models import ROUNDS, XGB_FITTERS

warnings.filterwarnings("ignore")
OUT.mkdir(parents=True, exist_ok=True)


def repeated_cv(X, t, e, objective, seeds=SEEDS, rounds=ROUNDS, **over):
    """Per-seed OOF predictions of one XGB objective ("cox" or "aft"), shape (n_seeds, n)."""
    fitter = XGB_FITTERS[objective]
    return repeated_oof(lambda a, b, c, d: fitter(a, b, c, d, rounds=rounds, **over), X, t, e, seeds)


def summarise(oofs, t, e, proxy, name, model, log_rows):
    full, prox = seed_scores(oofs, t, e, proxy)
    row = {"experiment": name, "model": model, "full_mean": round(float(np.mean(full)), 4),
           "full_sd": round(float(np.std(full)), 4), "proxy_mean": round(float(np.mean(prox)), 4),
           "proxy_sd": round(float(np.std(prox)), 4),
           "seeds_full": ",".join(f"{v:.4f}" for v in full),
           "seeds_proxy": ",".join(f"{v:.4f}" for v in prox)}
    log_rows.append(row)
    print(f"{name:42s} {model:8s} full {row['full_mean']:.4f}±{row['full_sd']:.4f} "
          f"| proxy {row['proxy_mean']:.4f}±{row['proxy_sd']:.4f}", flush=True)
    return row


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "ablations"
    t0 = time.time()
    # trial-proxy reference slice computed from the base feature table
    X0, y, _, _ = build_design_v3(drop_qrs_pr=True, use_clinical=False, use_physio=False, use_ordinal=False)
    # built from the raw tables, so it does not depend on one-hot columns in the design
    proxy = trial_proxy_mask(X0.index)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    print(f"n={len(t)} events={e.sum()} proxy_n={proxy.sum()} proxy_events={e[proxy].sum()}")

    log_rows = []
    configs = [
        ("v2_base(qrs dropped)", dict(use_clinical=False, use_physio=False, use_ordinal=False)),
        ("+ordinal", dict(use_clinical=False, use_physio=False, use_ordinal=True)),
        ("+ordinal+clinical", dict(use_clinical=True, use_physio=False, use_ordinal=True)),
        ("+ordinal+physio", dict(use_clinical=False, use_physio=True, use_ordinal=True)),
        ("full_v3", dict(use_clinical=True, use_physio=True, use_ordinal=True)),
        ("full_v3_no_schedule", dict(use_clinical=True, use_physio=True, use_ordinal=True,
                                     drop_schedule=True)),
        ("full_v3_no_schedule_prune8", dict(use_clinical=True, use_physio=True, use_ordinal=True,
                                            drop_schedule=True, prune_min=8)),
        ("full_v3_prune8", dict(use_clinical=True, use_physio=True, use_ordinal=True, prune_min=8)),
    ]
    if mode == "screen":
        # 1-seed screen (fast): seed 42, 5 folds, both XGB models
        for name, kw in configs:
            Xd, yy, Xted, info = build_design_v3(**kw)
            Xv = Xd.to_numpy(float)
            for obj in ["cox", "aft"]:
                oofs = repeated_cv(Xv, t, e, obj, seeds=[42])
                summarise(oofs, t, e, proxy, name, f"xgb_{obj}", log_rows)
            print(f"   [{time.time()-t0:6.1f}s] cols={Xd.shape[1]}", flush=True)

    elif mode == "finalists":
        # 5x5 repeated CV for the chosen finalist configurations (both models)
        selected = sys.argv[2].split(",") if len(sys.argv) > 2 else [
            "full_v3_no_schedule_prune8", "full_v3"]
        for name, kw in configs:
            if name not in selected:
                continue
            Xd, yy, Xted, info = build_design_v3(**kw)
            Xv = Xd.to_numpy(float)
            for obj in ["cox", "aft"]:
                oofs = repeated_cv(Xv, t, e, obj, seeds=SEEDS)
                summarise(oofs, t, e, proxy, name, f"xgb_{obj}", log_rows)
            print(f"   [{time.time()-t0:6.1f}s] cols={Xd.shape[1]}", flush=True)

    df = pd.DataFrame(log_rows)
    outfile = OUT / f"exp_v3_{mode}.csv"
    df.to_csv(outfile, index=False)
    print("wrote", outfile, "| total time", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
