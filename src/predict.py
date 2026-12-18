"""Train the CV-best ensemble on all training data and write submission.csv.

Ensemble = rank-average of Coxnet (elastic net), Random Survival Forest, GBSA, XGBoost Cox
and XGBoost AFT — the 4-model blend scored 0.6221 pooled OOF Harrell C in 5-fold CV.

Predictions are ranks scaled to [0, 1]; higher = higher progression risk. The test files are
read dynamically (the public split is a 6-patient placeholder; hidden rerun replaces it).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cv import make_folds  # noqa: E402
from run_models import (  # noqa: E402
    SEED,
    build_design,
    fit_predict_coxnet,
    fit_predict_gbsa,
    fit_predict_rsf,
    fit_predict_xgb_aft,
    fit_predict_xgb_cox,
)


def main():
    Xd, y, Xted, dropped = build_design()
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = Xd.to_numpy(float)
    Xtv = Xted.to_numpy(float)

    preds = {}
    # Coxnet: inner-CV alpha on all train
    inner = make_folds(t, e, n_splits=5, seed=SEED)
    _, p_cox, info = fit_predict_coxnet(Xv, t, e, Xtv, Xtv, l1_ratio=0.5, inner_folds=inner)
    print("coxnet", info)
    preds["coxnet"] = p_cox
    _, p_rsf, _ = fit_predict_rsf(Xv, t, e, Xtv, Xtv)
    preds["rsf"] = p_rsf
    _, p_gbsa, _ = fit_predict_gbsa(Xv, t, e, Xtv, Xtv)
    preds["gbsa"] = p_gbsa
    _, p_xc, _ = fit_predict_xgb_cox(Xv, t, e, Xtv, Xtv)
    preds["xgb_cox"] = p_xc
    _, p_xa, _ = fit_predict_xgb_aft(Xv, t, e, Xtv, Xtv)
    preds["xgb_aft"] = p_xa

    def rk(a):
        return rankdata(a) / len(a)

    final = np.mean([rk(p) for p in preds.values()], axis=0)
    sub = pd.DataFrame({"USUBJID": Xted.index.to_numpy(), "prediction": final})
    # align to sample_submission order (row order is aligned automatically by Kaggle)
    ss = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    sub = ss[["USUBJID"]].merge(sub, on="USUBJID", how="left")
    assert sub["USUBJID"].notna().all() and sub["prediction"].notna().all()
    assert np.isfinite(sub["prediction"]).all()
    sub.to_csv(ROOT / "submission.csv", index=False)
    print(sub.to_string(index=False))
    print("wrote", ROOT / "submission.csv")


if __name__ == "__main__":
    main()
