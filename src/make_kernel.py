"""Generate the standalone Kaggle Code Competition script + metadata for the XGBoost blend.

The Kaggle CPU image has no scikit-survival and code-competition kernels have no internet,
so the submission kernel uses XGBoost survival:cox + survival:aft (both in the Kaggle image).
The richer 5-model blend (Coxnet/RSF/GBSA/XGB) lives in the local CV pipeline (src/run_models.py).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KDIR = ROOT / "kaggle_kernel"
KDIR.mkdir(parents=True, exist_ok=True)

TAIL = '''

# =====================================================================================
# Modelling - XGBoost survival:cox + survival:aft rank-average blend
# =====================================================================================
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
SEED = 42
CATS = ["ETHNIC", "AGEGROUP", "STAGEINIT", "STAGEBSL", "HISTGRAD", "MENOSTAT"]


def find_data_root():
    """Locate the competition data dir (train.csv + train/ tables) dynamically."""
    import glob
    cands = sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True))
    for c in cands:
        p = Path(c).parent
        if (p / "train").is_dir():
            return p
    raise FileNotFoundError("train.csv not found under /kaggle/input")


def build_design(root):
    X, y, Xte = build_datasets(root)
    Xte = Xte.reindex(columns=X.columns)
    nun = X.nunique(dropna=True)
    keep = nun[nun > 1].index.tolist()
    Xd, Xted = X[keep].copy(), Xte[keep].copy()
    for c in CATS:
        if c not in Xd.columns:
            continue
        cats = sorted(set(Xd[c].dropna().unique()) | set(Xted[c].dropna().unique()))
        dd = pd.get_dummies(pd.Categorical(Xd[c], categories=cats), prefix=c, dummy_na=True)
        dd.index = Xd.index
        dt = pd.get_dummies(pd.Categorical(Xted[c], categories=cats), prefix=c, dummy_na=True)
        dt.index = Xted.index
        Xd = pd.concat([Xd.drop(columns=[c]), dd], axis=1)
        Xted = pd.concat([Xted.drop(columns=[c]), dt.reindex(columns=dd.columns, fill_value=0)], axis=1)
    Xted = Xted.reindex(columns=Xd.columns, fill_value=0)
    return Xd, y, Xted


def main():
    print("xgboost", xgb.__version__, "pandas", pd.__version__, "numpy", np.__version__)
    root = find_data_root()
    print("data root:", root)
    Xd, y, Xted = build_design(root)
    t = y["PROGRESSDAY"].to_numpy(float); e = y["PROGRESS"].to_numpy(int)
    Xv = Xd.to_numpy(float); Xtv = Xted.to_numpy(float)
    print("design", Xv.shape, "test", Xtv.shape)

    params = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.03, max_depth=3,
                  subsample=0.8, colsample_bytree=0.4, min_child_weight=10, reg_lambda=2.0,
                  tree_method="hist", seed=SEED)
    # 1) XGBoost survival:cox (higher output = higher hazard/risk)
    dtr = xgb.DMatrix(Xv, label=np.where(e == 1, t, -t), missing=np.nan)
    bst = xgb.train(params, dtr, num_boost_round=400)
    p_xc = bst.predict(xgb.DMatrix(Xtv))

    # 2) XGBoost survival:aft (risk = -predicted survival time)
    dtr2 = xgb.DMatrix(Xv)
    dtr2.set_float_info("label_lower_bound", t.astype(float))
    dtr2.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    params2 = dict(params); params2.update(objective="survival:aft", eval_metric="aft-nloglik")
    bst2 = xgb.train(params2, dtr2, num_boost_round=400)
    p_xa = -bst2.predict(xgb.DMatrix(Xtv))

    def rk(a):
        return rankdata(a) / len(a)

    final = 0.5 * rk(p_xc) + 0.5 * rk(p_xa)
    sub = pd.DataFrame({"USUBJID": Xted.index.to_numpy(), "prediction": final})
    ss_path = root / "sample_submission.csv"
    if ss_path.exists():
        ss = pd.read_csv(ss_path)
        sub = ss[["USUBJID"]].merge(sub, on="USUBJID", how="left")
        assert sub["prediction"].notna().all(), "missing predictions for test IDs"
    assert len(sub) == len(Xted) and sub["USUBJID"].is_unique
    assert np.isfinite(sub["prediction"]).all()
    sub.to_csv("submission.csv", index=False)
    print(sub.head().to_string(index=False))
    print("wrote submission.csv", sub.shape)


if __name__ == "__main__":
    main()
'''

code = '''# Novartis - Breast Cancer Progression Prediction — Day-99 landmark survival blend
# Feature builder (copied from the project repository) + XGBoost Cox/AFT rank-average ensemble.
# Local 5-fold CV (train STUDYTYPE=2, pooled OOF Harrell C): XGB-Cox 0.613, XGB-AFT 0.612,
# their rank blend 0.615. (The local 5-model blend with Coxnet/RSF/GBSA reaches 0.622 but
# those libraries are not in the offline Kaggle CPU image.)
''' + (ROOT / "src" / "build_features.py").read_text() + TAIL

(KDIR / "novartis_blend.py").write_text(code)

meta = {
    "id": "sanyaoluameye/novartis-breast-cancer-eda-survival-blend",
    "title": "Novartis Breast Cancer — EDA + survival blend",
    "code_file": "novartis_blend.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["novartis-breastcancer"],
    "kernel_sources": [],
    "model_sources": [],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", KDIR)
