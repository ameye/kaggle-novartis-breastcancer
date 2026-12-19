"""Round 3: repeated-CV harness + design ablations (Phase 1-2 of the method note).

Metrics logged for every experiment:
  - full pooled OOF Harrell's C (mean ± SD across 5 seeds, each 5-fold)
  - trial-proxy OOF Harrell's C on META==1 & baseline ECOG<=1 & complete receptor records
    (QRS/PR features are dropped from the design globally, so the slice is also masked)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

OUT = ROOT / "reports" / "models"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 7, 2025, 101, 314]

COX_PARAMS = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.02, max_depth=3,
                  subsample=0.9, colsample_bytree=0.2, min_child_weight=5, reg_lambda=1.0,
                  tree_method="hist", seed=42)
AFT_PARAMS = dict(objective="survival:aft", eval_metric="aft-nloglik", eta=0.02, max_depth=2,
                  subsample=0.7, colsample_bytree=0.2, min_child_weight=15, reg_lambda=10.0,
                  tree_method="hist", seed=42)
ROUNDS = 800


def xgb_predict(objective, Xtr, t, e, Xva, rounds=ROUNDS, **over):
    if objective == "cox":
        params = dict(COX_PARAMS); params.update(over)
        d = xgb.DMatrix(Xtr, label=np.where(e == 1, t, -t), missing=np.nan)
        bst = xgb.train(params, d, num_boost_round=rounds)
        return bst.predict(xgb.DMatrix(Xva, missing=np.nan))
    params = dict(AFT_PARAMS); params.update(over)
    d = xgb.DMatrix(Xtr, missing=np.nan)
    d.set_float_info("label_lower_bound", t.astype(float))
    d.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    bst = xgb.train(params, d, num_boost_round=rounds)
    return -bst.predict(xgb.DMatrix(Xva, missing=np.nan))


def repeated_cv(X, t, e, objective, seeds=SEEDS, rounds=ROUNDS, **over):
    """Return (per-seed OOF predictions list, list of (trial_proxy_mask))."""
    oofs = []
    for seed in seeds:
        folds = make_folds(t, e, n_splits=5, seed=seed)
        oof = np.zeros(len(t))
        for tr, va in folds:
            oof[va] = xgb_predict(objective, X[tr], t[tr], e[tr], X[va], rounds=rounds, **over)
        oofs.append(oof)
    return np.array(oofs)


def summarise(oofs, t, e, proxy, name, model, log_rows):
    full = [_c_index_one(o, t, e) for o in oofs]
    prox = [_c_index_one(o[proxy], t[proxy], e[proxy]) for o in oofs]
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
    # map back through raw columns present in base design after one-hot: META, ECOG_first, REC_STATUS_*
    # rebuild the proxy mask directly from the raw data to avoid one-hot dependencies
    tr = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False).set_index("USUBJID").loc[X0.index]
    ecog = pd.read_csv(ROOT / "data" / "train" / "ECOG.csv").sort_values(["USUBJID", "ECOGDAY"])
    ecog_first = ecog.groupby("USUBJID")["ECOG"].first().reindex(X0.index)
    rec = tr[["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]]
    proxy = (tr["META"].eq(1) & ecog_first.le(1) & rec.notna().all(axis=1)).to_numpy()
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
