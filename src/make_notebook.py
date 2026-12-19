"""Build the shareable Kaggle notebook (.ipynb) for the competition.

Self-contained: feature builder (from src/build_features.py), 5-fold CV check, final
XGBoost Cox + AFT fit and submission.csv writer. Works in the offline Kaggle CPU image
(no scikit-survival needed) and locally when run from the project root.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "novartis_breastcancer_xgb_blend.ipynb"
OUT.parent.mkdir(parents=True, exist_ok=True)


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.splitlines(keepends=True)}


feat_src = (ROOT / "src" / "build_features.py").read_text()
feat_src = feat_src.replace("from __future__ import annotations\n", "")

cells = []

cells.append(md("""# Novartis — Breast Cancer Progression Prediction

**Day-99 landmark survival model — XGBoost Cox + AFT rank blend**

[Competition](https://www.kaggle.com/competitions/novartis-breastcancer) · Featured Code Competition

Predict the relative risk of early disease progression from a patient's history and the first 99 days
of treatment. Submissions are scored by the **Domain-Stratified Harrell's Concordance Index** (Harrell's C
within each `STUDYTYPE` stratum: interventional trial vs observational registry, averaged 50/50).
Higher prediction = higher risk of progression.

## Approach

1. **Patient-level feature engineering** from the 291 baseline columns and the 8 longitudinal /
   prior-therapy tables (`VS`, `ECOG`, `ECG`, `QS1`, `QS2`, `PriorMED`, `PriorRAD`, `PriorSUR`), all
   restricted to records on or before Day 99: last / first / baseline / mean / min / max / std,
   slope per 100 days, change from baseline, number of assessments, prior-therapy timing and counts.
2. **Design matrix**: drop columns that are constant in training (60 all-zero columns + aliases that only
   activate in the hidden `STUDYTYPE = 1` test stratum), one-hot encode the 6 baseline categoricals with an
   explicit missing level, leave structural missingness as `NaN` for XGBoost.
3. **Validation**: 5-fold CV stratified on (event × follow-up-time quartile); pooled out-of-fold Harrell C.
4. **Model**: XGBoost `survival:cox` and `survival:aft` (risk = −predicted survival time), rank-averaged.
5. **Submission**: `submission.csv` with `USUBJID,prediction`, aligned to `test.csv` dynamically — never
   assumes the public 6-patient placeholder size.

## How to use this notebook in the competition

1. Upload / create a notebook from this file on Kaggle.
2. *File → Settings* (or right sidebar): set **Internet: Off** (code-competition requirement).
3. *Add Input → Competition → Novartis - Breast Cancer Progression Prediction* so the data is mounted
   under `/kaggle/input/...` (the kernel finds it automatically).
4. **Run All**. The last cell writes `submission.csv` (visible under *Output*).
5. *Submit to competition* → choose this kernel version and the file `submission.csv`.

**Local CV (train, STUDYTYPE = 2, n = 1,146, 606 events):** XGB-Cox 0.613, XGB-AFT 0.612,
rank blend **0.615** pooled out-of-fold Harrell C. (A local 5-model blend that adds Coxnet + RSF +
GBSA reaches 0.622, but scikit-survival is not installed in the offline Kaggle image.)
"""))

cells.append(md("## 0 · Imports and settings"))
cells.append(code('''import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
SEED = 42
pd.set_option("display.width", 140)

print("numpy", np.__version__, "| pandas", pd.__version__, "| xgboost", xgb.__version__)
'''))

cells.append(md("""## 1 · Data

The data path is discovered at runtime: on Kaggle the competition files live under `/kaggle/input/...`;
locally they live in `data/`. The public `test.csv` is a 6-patient placeholder — the code never hardcodes
row counts or IDs, so it works unchanged when the rerun swaps in the hidden cohort.
"""))
cells.append(code('''def find_data_root() -> Path:
    """Locate the competition data directory (train.csv + train/ tables)."""
    for c in sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True)):
        p = Path(c).parent
        if (p / "train").is_dir():
            return p
    for c in [Path("data"), Path("/opt/data/kaggle-novartis-breastcancer/data")]:
        if (c / "train.csv").exists() and (c / "train").is_dir():
            return c
    raise FileNotFoundError("Competition data not found (add the competition as an input on Kaggle)")


DATA = find_data_root()
print("Data root:", DATA)

train_raw = pd.read_csv(DATA / "train.csv", low_memory=False)
test_raw = pd.read_csv(DATA / "test.csv", low_memory=False)
print("train:", train_raw.shape, "| test:", test_raw.shape)
print("STUDYTYPE train:", train_raw["STUDYTYPE"].value_counts().to_dict(),
      "| test:", test_raw["STUDYTYPE"].value_counts().to_dict())
print("events:", int(train_raw["PROGRESS"].sum()), f"({100 * train_raw['PROGRESS'].mean():.1f}%)")
print("PROGRESSDAY: min", train_raw["PROGRESSDAY"].min(), "median", train_raw["PROGRESSDAY"].median(),
      "max", train_raw["PROGRESSDAY"].max())
'''))

cells.append(md("""## 2 · Feature engineering

One row per patient. The same function is applied to train and test, so column order cannot drift.

- `VS` — heart rate, systolic/diastolic BP, weight, height: first/base/last/mean/min/max/std, change, slope.
- `ECOG` — first/last/max/mean, any ≥1 / ≥2, worsened flag, last assessment day.
- `ECG` — QTcF, QT, QRS, PR, RR, ECG heart rate summaries; QT interval categories.
- `QS1` / `QS2` — EORTC QLQ-C30 (SCORE1–3) and QLQ-BR23 (SCORE4–5) baseline/last/change/slope.
- `PriorMED` / `PriorRAD` / `PriorSUR` — number of regimens, drug-class counts, setting, best response,
  discontinuation reason, time since last regimen/RT/surgery (no prior therapy = count 0, not missing).
- Baseline counts: SAE / CTCAE ≥3 / medical history / concomitant medication totals and masked
  MedDRA SOC/HLG & ATC count columns (structural blanks filled with 0 where the parent count is 0).
"""))
cells.append(code(feat_src))

cells.append(md("""### Design matrix

- Drop columns that are constant in train (71 columns: 60 all-zero including `THERAPY5` and study-specific
  alias columns, plus engineered constants). They carry no learnable signal and only activate in the hidden
  `STUDYTYPE = 1` test stratum.
- One-hot encode the 6 multi-level categoricals (`ETHNIC`, `AGEGROUP`, `STAGEINIT`, `STAGEBSL`,
  `HISTGRAD`, `MENOSTAT`) including an explicit missing level.
- Leave remaining missing values as `NaN` — XGBoost handles them natively.
"""))
cells.append(code('''CATS = ["ETHNIC", "AGEGROUP", "STAGEINIT", "STAGEBSL", "HISTGRAD", "MENOSTAT"]

train_feat, y, test_feat = build_datasets(DATA)
test_feat = test_feat.reindex(columns=train_feat.columns)

nun = train_feat.nunique(dropna=True)
keep = nun[nun > 1].index.tolist()
Xd, Xted = train_feat[keep].copy(), test_feat[keep].copy()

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

print("engineered features:", train_feat.shape[1],
      "| dropped train-constant:", train_feat.shape[1] - len(keep),
      "| design columns:", Xd.shape[1])
print("train:", Xd.shape, "| test:", Xted.shape)
print("columns with >50% missing (design):", int((Xd.isna().mean() > 0.5).sum()))
Xd.head()
'''))

cells.append(md("""## 3 · Validation

The competition metric is Harrell's C within each `STUDYTYPE` stratum, averaged. Training contains only
`STUDYTYPE = 2`, so CV measures the observational stratum: **5-fold stratified on (event × follow-up-time
quartile)**, pooled out-of-fold Harrell C (higher prediction = higher risk, ties count 0.5, equal-time event
pairs excluded — identical to `lifelines.utils.concordance_index(time, -pred, event)`).
"""))
cells.append(code('''def c_index(pred, time, event):
    """Harrell's C for one stratum; higher pred = higher risk."""
    pred = np.asarray(pred, float); time = np.asarray(time, float); event = np.asarray(event, int)
    order = np.argsort(time, kind="mergesort")
    t, e, r = time[order], event[order], pred[order]
    num = den = 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        gt = np.nonzero(t > t[i])[0]
        if gt.size:
            den += gt.size
            num += float(np.sum(r[i] > r[gt])) + 0.5 * float(np.sum(r[i] == r[gt]))
        eq = np.nonzero((t == t[i]) & (e == 0))[0]
        if eq.size:
            den += eq.size
            num += float(np.sum(r[i] > r[eq])) + 0.5 * float(np.sum(r[i] == r[eq]))
    return num / den if den else float("nan")


def make_folds(time, event, n_splits=5, seed=SEED):
    bins = pd.qcut(pd.Series(time), 4, labels=False, duplicates="drop")
    strata = pd.Series(event).astype(int).astype(str) + "_" + bins.astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(time)), strata))


def xgb_cox_predict(Xtr, t, e, Xva, rounds=400):
    """XGBoost survival:cox -> higher output = higher hazard."""
    dtr = xgb.DMatrix(Xtr, label=np.where(e == 1, t, -t), missing=np.nan)
    params = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.03, max_depth=3,
                  subsample=0.8, colsample_bytree=0.4, min_child_weight=10, reg_lambda=2.0,
                  tree_method="hist", seed=SEED)
    bst = xgb.train(params, dtr, num_boost_round=rounds)
    return bst.predict(xgb.DMatrix(Xva))


def xgb_aft_predict(Xtr, t, e, Xva, rounds=400):
    """XGBoost survival:aft -> risk = -predicted survival time."""
    dtr = xgb.DMatrix(Xtr, missing=np.nan)
    dtr.set_float_info("label_lower_bound", t.astype(float))
    dtr.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    params = dict(objective="survival:aft", eval_metric="aft-nloglik", eta=0.03, max_depth=3,
                  subsample=0.8, colsample_bytree=0.4, min_child_weight=10, reg_lambda=2.0,
                  tree_method="hist", seed=SEED)
    bst = xgb.train(params, dtr, num_boost_round=rounds)
    return -bst.predict(xgb.DMatrix(Xva))


print("metric and model helpers defined")
'''))

cells.append(md("### 5-fold cross-validation (out-of-fold Harrell C)"))
cells.append(code('''t = y["PROGRESSDAY"].to_numpy(float)
e = y["PROGRESS"].to_numpy(int)
X = Xd.to_numpy(float)

folds = make_folds(t, e, n_splits=5, seed=SEED)
oof_cox = np.zeros(len(X))
oof_aft = np.zeros(len(X))
fold_scores = []

for k, (tr, va) in enumerate(folds):
    oof_cox[va] = xgb_cox_predict(X[tr], t[tr], e[tr], X[va])
    oof_aft[va] = xgb_aft_predict(X[tr], t[tr], e[tr], X[va])
    blend_k = 0.5 * rankdata(oof_cox[va]) + 0.5 * rankdata(oof_aft[va])
    fold_scores.append(c_index(blend_k, t[va], e[va]))
    print(f"fold {k}: n={len(va)} | cox={c_index(oof_cox[va], t[va], e[va]):.4f} "
          f"| aft={c_index(oof_aft[va], t[va], e[va]):.4f} | blend={fold_scores[-1]:.4f}")

blend_oof = 0.5 * (rankdata(oof_cox) / len(X)) + 0.5 * (rankdata(oof_aft) / len(X))
print(f"\\nPOOLED OOF Harrell C — XGB-Cox {c_index(oof_cox, t, e):.4f} | XGB-AFT {c_index(oof_aft, t, e):.4f} "
      f"| rank blend {c_index(blend_oof, t, e):.4f} (fold SD {np.std(fold_scores):.4f})")
'''))

cells.append(md("""## 4 · Final model and submission

Both XGBoost models are refit on all 1,146 training patients, applied to the dynamically-read test cohort,
rank-averaged, aligned to `sample_submission.csv`, validated and written to `submission.csv`.
"""))
cells.append(code('''Xte = Xted.to_numpy(float)

p_cox = xgb_cox_predict(X, t, e, Xte)
p_aft = xgb_aft_predict(X, t, e, Xte)

rk = lambda a: rankdata(a) / len(a)
pred = 0.5 * rk(p_cox) + 0.5 * rk(p_aft)

sub = pd.DataFrame({"USUBJID": Xted.index.to_numpy(), "prediction": pred})

ss_path = DATA / "sample_submission.csv"
if ss_path.exists():
    ss = pd.read_csv(ss_path)
    sub = ss[["USUBJID"]].merge(sub, on="USUBJID", how="left")

assert len(sub) == len(Xted), "row count must match test.csv"
assert sub["USUBJID"].is_unique, "duplicate USUBJID"
assert sub["prediction"].notna().all(), "missing predictions"
assert np.isfinite(sub["prediction"].to_numpy()).all(), "non-finite predictions"

sub.to_csv("submission.csv", index=False)
print("wrote submission.csv:", sub.shape)
print(sub.head(10).to_string(index=False))
'''))

cells.append(md("""## Notes / design decisions

- **Study shift.** Train is 100% `STUDYTYPE = 2` (observational). The hidden test adds `STUDYTYPE = 1`
  (~346 patients). Columns that are constant/all-zero in train (60 of them, e.g. `THERAPY5` and 59 alias
  columns) are dropped: a tree can learn no weight for them, and letting them split in the hidden set would
  be pure extrapolation. `ECG` QRS/PR are always missing for `STUDYTYPE = 1`; XGBoost handles the missingness.
- **Structural missingness.** Prior-therapy counts are set to 0 when a patient has no `PriorMED` rows (and
  the `has_PriorMED` indicator is kept). SAE/CTC/MH SOC/HLG blocks are zero-filled only where the parent
  count is 0; where the parent count is > 0 but the coded block is blank (rare pruned MedDRA terms) the value
  stays `NaN`.
- **CV design.** Folds are stratified on (event × follow-up-time quartile); all preprocessing is fit inside
  each fold (XGBoost needs no imputation, so there is nothing else to leak).
- **Metric.** `c_index()` above matches `lifelines.utils.concordance_index(time, -prediction, event)` on
  every check in the accompanying report.
- Code and full EDA/modelling report: https://github.com/ameye/kaggle-novartis-breastcancer
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13.0"},
        "kaggle": {"accelerator": "none", "dataSources": [], "isGpuEnabled": False,
                   "isInternetEnabled": False, "language": "python", "sourceType": "notebook"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
OUT.write_text(json.dumps(nb, indent=1))
print("wrote", OUT, "cells:", len(cells))

# also dump a plain script of the code cells for a local smoke test
script = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
(ROOT / "notebooks" / "_smoke_test_notebook.py").write_text(script)
print("wrote smoke-test script")
