"""Build notebook v3: keeps the v2 EDA cells, replaces the modelling cells with the round-3 stack.

v3 changes: updated feature builder (hygiene, AUC, uncoded residuals, sorted ECOG, count zero-fill),
v3 clinical/physiological feature blocks, QRS/PR features dropped, ordinal copies, receptor tuple,
CatBoost SurvivalAft (interval labels) optional, bagged test predictions, within-STUDYTYPE rank blending.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_NB = ROOT / "notebooks" / "novartis_breastcancer_xgb_blend.ipynb"
OUT = ROOT / "notebooks" / "novartis_breastcancer_v4.ipynb"


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.splitlines(keepends=True)}


old = json.loads(SRC_NB.read_text())
old_cells = old["cells"]
# keep everything up to (not including) the v2 "## 3 · Feature engineering" markdown cell
cut = next(i for i, c in enumerate(old_cells)
           if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 3 · Feature engineering"))
kept = old_cells[:cut]

# ---- updated title cell
kept[0] = md("""# Novartis — Breast Cancer Progression Prediction

**EDA + Day-99 landmark survival model (v3): hygiene fixes, clinical/physiological blocks,
XGBoost Cox/AFT + CatBoost SurvivalAft, bagged predictions, stratum-aware rank blend**

[Competition](https://www.kaggle.com/competitions/novartis-breastcancer) · Featured Code Competition

Predict the relative risk of early disease progression from a patient's history and the first 99 days
of treatment. Score: **Domain-Stratified Harrell's C** — Harrell's C computed within each `STUDYTYPE`
stratum (interventional trial vs observational registry) and averaged 50/50. Higher = higher risk.

## Contents
1. Data and metric helpers
2. Exploratory data analysis — outcome, missingness, coverage, survival strata, univariate C
3. Feature engineering — baseline + 8 longitudinal/prior-therapy tables, hygiene fixes, clinical and
   physiological blocks
4. Design matrix — drop train-constant and ECG QRS/PR features, ordinal copies, one-hot categoricals
5. Validation — 5-fold CV stratified on (event × follow-up quartile), OOF Harrell C per model and blend
6. Final model — bagged over folds/seeds, rank blend normalised **within each STUDYTYPE stratum**
7. Interpretation — gain-based feature importance

## How to use in the competition
1. Upload / create a notebook from this file on Kaggle; **Settings → Internet: Off**.
2. *Add Input → Competition → Novartis - Breast Cancer Progression Prediction*.
3. **Run All** → the final code cell writes `submission.csv` (visible under *Output*).
4. *Submit to competition* → this kernel version, file `submission.csv`.

**Repeated CV (5 seeds × 5 folds, train STUDYTYPE = 2, n = 1,146, 606 events):** pooled OOF Harrell C —
5-model equal rank blend (XGB-Cox + XGB-AFT + CatBoost + RSF + Coxnet) **0.6295 ± 0.0038** (trial-proxy
slice 0.6168 ± 0.0028); 3-model XGB/CatBoost blend 0.6260; CatBoost 0.6231; XGB-AFT 0.6205; RSF 0.6182;
XGB-Cox 0.6149. This notebook runs a single-seed 5-fold CV for speed and then bagged final predictions
across folds/seeds.
""")

build_features_src = (ROOT / "src" / "build_features.py").read_text().replace(
    "from __future__ import annotations\n", "")
design_src = (ROOT / "src" / "design_v3.py").read_text()
design_src = design_src.replace("from __future__ import annotations\n", "")
design_src = design_src.replace("import sys\n", "")
design_src = re.sub(r"ROOT = Path\(__file__\)\.resolve\(\)\.parent\.parent\n", "", design_src)
design_src = re.sub(r"sys\.path\.insert\(0, str\(ROOT / \"src\"\)\)\n", "", design_src)
design_src = design_src.replace("from build_features import build_datasets  # noqa: E402\n", "")

cells = [kept[0]]

cells.append(md("""## 0.1 · Offline install of scikit-survival (RSF + Coxnet)

The Kaggle offline image ships scikit-learn 1.6.1, which scikit-survival 0.28 cannot import; the three
official PyPI wheels (sksurv 0.28, sklearn 1.9.1, narwhals) are published as a public dataset
(`sanyaoluameye/sksurv-028-sklearn-191-cp313`) so the notebook can install them with Internet off.
Locally they are already installed, so this cell is a no-op.
"""))
cells.append(code("""import sys as _sys, subprocess as _sp, glob as _g
_wh = sorted(_g.glob("/kaggle/input/**/*.whl", recursive=True))
if _wh:
    _sp.run([_sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *_wh], check=True)
    print("installed", len(_wh), "wheels")
try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    from sklearn.impute import SimpleImputer
    HAVE_SKSURV = True
except Exception as _e:
    HAVE_SKSURV = False
    print("scikit-survival import failed:", repr(_e))
print("scikit-survival available:", HAVE_SKSURV)
"""))

cells += kept[1:]

cells.append(md("""## 3 · Feature engineering

One row per patient; the same code runs on train and test so column order cannot drift. All records
are restricted to Day ≤ 99.

- `VS`, `ECG`, `QS1`, `QS2` — first/base/last/mean/min/max/std, change from baseline, slope per 100 days,
  last assessment day, days since last, plus time-weighted trapezoidal means.
- `ECOG` — first/last/max/mean, any ≥1/≥2, worsened flag (now sorted by assessment day before aggregation).
- `PriorMED` / `PriorRAD` / `PriorSUR` — counts, drug-class counts, setting, best response, discontinuation
  reason, recency, span; absent records give count 0 (not NaN) after train/test column alignment.
- Baseline counts: SAE / CTCAE ≥3 / medical history / CM blocks with structural blanks zero-filled when the
  parent count is 0; **uncoded-event residuals** `SAE_uncoded_n`, `CTC_uncoded_n`, `MH_uncoded_n`.
- **Hygiene fixes**: physiological plausibility winsorisation before aggregation (QTcF 300–600 ms,
  RR 300–2000 ms, SBP 60–260, DBP 30–160, HR 30–200), sentinel 99 in `HISTGRAD` → NaN (ETHNIC 97/98 are
  legitimate categories and are kept).
"""))
cells.append(code(build_features_src))

cells.append(md("""### 3.1 Clinical, physiological and interaction blocks (v3)

- **v2 block** — metastatic-site count, receptor count/missing flags, weight-loss ≥5/≥10%, QTcF >480/500,
  prior-therapy recency ≤365/730 d, therapy span, log prior start, baseline ECOG ≥1, row missing count.
- **Clinical block** — de novo Stage IV flag, diagnosis-to-therapy / surgery-to-therapy gaps, adjuvant
  endocrine-resistance flag, backbone-by-history interactions (fulvestrant / NSAI × prior regimens,
  recency, drug classes), METALOC4 interactions, **joint 3-receptor phenotype** (one-hot tuple).
- **Physiological block** — BMI (baseline/last/change/% change), shock index, pulse pressure, MAP
  (baseline/last/change), QTcF delta and hold flags (≥30 / ≥60 ms), EORTC MID deterioration flags
  (≥10-point change), symptom/function ratio, early-deterioration frailty score.
"""))
cells.append(code(design_src))

cells.append(md("""## 4 · Design matrix (full_v3)

`build_design_v3(DATA, ...)` with `use_clinical=True, use_physio=True, use_ordinal=True` and
`drop_qrs_pr=True`: the 24 ECG QRS/PR-derived features are removed permanently (always missing for
`STUDYTYPE = 1`; masking them did not hurt CV), train-constant columns are dropped, the four ordinal
scales keep numeric copies alongside the one-hot encodings, and the 7 categoricals are one-hot encoded
with explicit missing levels. Missing values stay `NaN` for XGBoost/CatBoost.
"""))
cells.append(code('''Xd, y, Xted, INFO = build_design_v3(DATA, use_clinical=True, use_physio=True,
                                   use_ordinal=True, drop_qrs_pr=True)

print("design columns:", Xd.shape[1], "| train:", Xd.shape, "| test:", Xted.shape)
print("dropped constant:", len(INFO["dropped_const"]), "| dropped QRS/PR:", len(INFO["dropped_qrs_pr"]))
print("test STUDYTYPE counts:", test_raw["STUDYTYPE"].value_counts().to_dict())
Xd.head(3)
'''))

cells.append(md("""## 5 · Validation and models

5-fold CV stratified on (event × follow-up-time quartile). Hyper-parameters are the round-2 tuned values:
- **XGB-Cox** `survival:cox`, eta .02, depth 3, colsample .2, subsample .9, min_child_weight 5, l2 1, 800 rounds
- **XGB-AFT** `survival:aft`, eta .02, depth 2, colsample .2, subsample .7, min_child_weight 15, l2 10, 800 rounds
- **CatBoost SurvivalAft** (if installed): interval labels `[t, t]` for events and `[t, -1]` for censored,
  `SurvivalAft:dist=Normal;scale=1.0`, 300 iterations, depth 4, lr .05; risk = −prediction.
- **Random Survival Forest** (scikit-survival): 500 trees, min leaf 15, sqrt features, median imputation.
- **Coxnet** (scikit-survival): elastic-net Cox, l1_ratio 0.5, alpha by inner 3-fold CV, standardised.

Repeated 5 × 5 CV (project repo, `src/exp_v4_rsf_repeat.py`) — the 5-model equal rank blend scores
**0.6295 ± 0.0038** full OOF C and **0.6168 ± 0.0028** on the trial-proxy slice (vs 0.6260 / 0.6120 for
the 3-model blend). This notebook runs one seed for speed.
"""))
cells.append(code('''def make_folds(time, event, n_splits=5, seed=SEED):
    bins = pd.qcut(pd.Series(time), 4, labels=False, duplicates="drop")
    strata = pd.Series(event).astype(int).astype(str) + "_" + bins.astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(time)), strata))


COX_PARAMS = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.02, max_depth=3,
                  subsample=0.9, colsample_bytree=0.2, min_child_weight=5, reg_lambda=1.0,
                  tree_method="hist", seed=SEED)
AFT_PARAMS = dict(objective="survival:aft", eval_metric="aft-nloglik", eta=0.02, max_depth=2,
                  subsample=0.7, colsample_bytree=0.2, min_child_weight=15, reg_lambda=10.0,
                  tree_method="hist", seed=SEED)
N_ROUNDS = 800

try:
    from catboost import CatBoostRegressor
    HAVE_CATBOOST = True
except Exception:
    HAVE_CATBOOST = False
print("catboost available:", HAVE_CATBOOST)


def xgb_cox_predict(Xtr, t, e, Xva):
    """XGBoost survival:cox — higher output = higher hazard."""
    d = xgb.DMatrix(Xtr, label=np.where(e == 1, t, -t), missing=np.nan)
    return xgb.train(COX_PARAMS, d, num_boost_round=N_ROUNDS).predict(xgb.DMatrix(Xva, missing=np.nan))


def xgb_aft_predict(Xtr, t, e, Xva):
    """XGBoost survival:aft — risk = -predicted survival time."""
    d = xgb.DMatrix(Xtr, missing=np.nan)
    d.set_float_info("label_lower_bound", t.astype(float))
    d.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    return -xgb.train(AFT_PARAMS, d, num_boost_round=N_ROUNDS).predict(xgb.DMatrix(Xva, missing=np.nan))


def cat_surv_aft_predict(Xtr, t, e, Xva, iters=300):
    """CatBoost SurvivalAft with interval labels: [t, t] event, [t, -1] right-censored. Risk = -pred."""
    yy = np.column_stack([t, np.where(e == 1, t, -1.0)])
    m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=iters, depth=4,
                          learning_rate=0.05, l2_leaf_reg=8.0, random_seed=SEED, thread_count=-1, verbose=0)
    m.fit(Xtr, yy)
    return -m.predict(Xva)


def rsf_predict(Xtr, t, e, Xva):
    """Random Survival Forest (scikit-survival) — higher output = higher risk."""
    imp = SimpleImputer(strategy="median").fit(Xtr)
    m = RandomSurvivalForest(n_estimators=500, min_samples_leaf=15, max_features="sqrt",
                             n_jobs=-1, random_state=SEED)
    m.fit(imp.transform(Xtr), Surv.from_arrays(e.astype(bool), t))
    return m.predict(imp.transform(Xva))


def coxnet_predict(Xtr, t, e, Xva):
    """Elastic-net Cox (scikit-survival); alpha selected by inner 3-fold CV."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    Xt = pre.fit_transform(Xtr)
    m = CoxnetSurvivalAnalysis(l1_ratio=0.5, n_alphas=30, alpha_min_ratio=0.02, max_iter=100000)
    m.fit(Xt, Surv.from_arrays(e.astype(bool), t))
    inner = make_folds(t, e, 3, SEED)
    best = None
    for a in m.alphas_:
        sc = float(np.mean([c_index(m.predict(pre.transform(Xtr[iv]), alpha=a), t[iv], e[iv])
                            for _, iv in inner]))
        if best is None or sc > best[1]:
            best = (a, sc)
    return m.predict(pre.transform(Xva), alpha=best[0])


print("model helpers ready")
'''))

cells.append(code('''t = y["PROGRESSDAY"].to_numpy(float)
e = y["PROGRESS"].to_numpy(int)
X = Xd.to_numpy(float)
folds = make_folds(t, e, n_splits=5, seed=SEED)

oof = {"xgb_cox": np.zeros(len(X)), "xgb_aft": np.zeros(len(X))}
if HAVE_CATBOOST:
    oof["cat_aft"] = np.zeros(len(X))
if HAVE_SKSURV:
    oof["rsf"] = np.zeros(len(X))
    oof["coxnet"] = np.zeros(len(X))

for k, (tr, va) in enumerate(folds):
    oof["xgb_cox"][va] = xgb_cox_predict(X[tr], t[tr], e[tr], X[va])
    oof["xgb_aft"][va] = xgb_aft_predict(X[tr], t[tr], e[tr], X[va])
    if HAVE_CATBOOST:
        oof["cat_aft"][va] = cat_surv_aft_predict(X[tr], t[tr], e[tr], X[va])
    if HAVE_SKSURV:
        oof["rsf"][va] = rsf_predict(X[tr], t[tr], e[tr], X[va])
        oof["coxnet"][va] = coxnet_predict(X[tr], t[tr], e[tr], X[va])
    print(f"fold {k} done")

rk = lambda a: rankdata(a) / len(a)
for k, v in oof.items():
    print(f"{k:8s} OOF C = {c_index(v, t, e):.4f}")

blend_oof = np.mean([rk(v) for v in oof.values()], axis=0)
print(f"equal rank blend of {len(oof)} models: OOF C = {c_index(blend_oof, t, e):.4f} (best in 5-seed CV)")
'''))

cells.append(md("""### 5.1 Shift robustness — what was checked and rejected

- **ECG QRS/PR features are dropped** from the design: they are always missing for `STUDYTYPE = 1`.
  (Masking them to NaN had not hurt CV, so removing them cannot cost accuracy and removes reliance on a
  trial-missing field.)
- **Dropping "visit-schedule" features** (`has_*`, `*_n`, `*_lastday`, `*_since_last`, `n_missing_row`) was
  tested in repeated CV and **rejected**: full CV fell (0.6215 → 0.6180 for XGB-Cox at seed 42) and the
  trial-proxy slice fell as well (0.6057 → 0.6020). They stay.
- **Pruning columns active in <8 training patients** was also tested and **rejected** (full CV fell
  0.6215 → 0.6155; proxy fell 0.6057 → 0.5958).
- The **trial-proxy slice** (META=1, baseline ECOG ≤1, complete receptor records; n=818, 453 events) is a
  crude internal surrogate for trial-like patients — `STUDYTYPE = 1` itself is unlabelled in train.
"""))

cells.append(md("""## 6 · Final model — bagged predictions and stratum-aware blend

Each model is trained on every fold of two seeds (10 models per family; CatBoost, RSF and Coxnet on one
seed for runtime) and its `test` predictions are averaged on the risk scale. The five model families are then
**rank-blended equally, separately inside each `STUDYTYPE` stratum** when every stratum has ≥20 patients
(the metric is computed within stratum); on a tiny placeholder the blend falls back to global ranks.
"""))
cells.append(code('''Xte = Xted.to_numpy(float)
test_study = test_raw.set_index("USUBJID").loc[Xted.index, "STUDYTYPE"].to_numpy()


def bagged_test_predict(model_fn, seeds=(SEED, 2025)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = model_fn(X[tr], t[tr], e[tr], Xte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))   # z-scaled risk scores
    return np.mean(acc, axis=0)


scores = {
    "xgb_cox": bagged_test_predict(xgb_cox_predict, seeds=(SEED, 2025)),
    "xgb_aft": bagged_test_predict(xgb_aft_predict, seeds=(SEED, 2025)),
}
if HAVE_CATBOOST:
    scores["cat_aft"] = bagged_test_predict(cat_surv_aft_predict, seeds=(SEED,))
if HAVE_SKSURV:
    scores["rsf"] = bagged_test_predict(rsf_predict, seeds=(SEED,))
    scores["coxnet"] = bagged_test_predict(coxnet_predict, seeds=(SEED,))


def stratum_rank_blend(score_dict, strata, weights=None):
    """Rank-average each model separately inside each STUDYTYPE stratum (equal weights)."""
    names = list(score_dict)
    w = np.ones(len(names)) / len(names) if weights is None else np.array(weights, float)
    vals, counts = np.unique(strata, return_counts=True)
    out = np.zeros(len(strata))
    if len(vals) > 1 and counts.min() >= 20:
        for s in vals:
            m = strata == s
            out[m] = sum(wi * rankdata(score_dict[n][m]) / m.sum() for n, wi in zip(names, w))
        return out
    return sum(wi * rankdata(score_dict[n]) / len(strata) for n, wi in zip(names, w))


pred = stratum_rank_blend(scores, test_study)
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
print("wrote submission.csv:", sub.shape, "| models:", list(scores))
print(sub.head(10).to_string(index=False))
'''))

cells.append(md("""## 7 · Interpretation — what drives the risk ranking

XGBoost gain importance from the full-train Cox model on the v3 design, aggregated by feature block.
Gain is spread thinly across hundreds of features; no single feature dominates.
"""))
cells.append(code('''dtr_full = xgb.DMatrix(X, label=np.where(e == 1, t, -t), missing=np.nan,
                       feature_names=list(Xd.columns))
bst_full = xgb.train(COX_PARAMS, dtr_full, num_boost_round=N_ROUNDS)
gain = pd.Series(bst_full.get_score(importance_type="gain")).sort_values(ascending=False)
gain_share = gain / gain.sum()


def block_of(col):
    for pre, name in [("VS_", "vitals"), ("BMI_", "vitals"), ("SI_", "vitals"), ("PP_", "vitals"),
                      ("MAP_", "vitals"), ("ECG_", "ECG"), ("ECOG", "ECOG"), ("QS1_", "QoL"),
                      ("QS2_", "QoL"), ("QS_", "QoL"), ("PM_", "prior therapy"), ("PR_", "prior therapy"),
                      ("PS_", "prior therapy"), ("GAP_", "prior therapy"), ("THERAPY", "interactions"),
                      ("METALOC4_x_", "interactions"), ("REC_pheno", "baseline"), ("n_missing_row", "schedule")]:
        if col.startswith(pre):
            return name
    if col.startswith(("SAE", "CTC", "MH", "CM", "has_")):
        return "safety/history counts"
    return "baseline"


by_block = gain_share.groupby(gain_share.index.map(block_of)).sum().sort_values(ascending=False)
display((by_block * 100).round(1).to_frame("gain %"))

fig, ax = plt.subplots(figsize=(9, 5))
top20 = (gain_share.head(20) * 100).iloc[::-1]
ax.barh(range(len(top20)), top20.values, color="#2E5EAA")
ax.set_yticks(range(len(top20))); ax.set_yticklabels(top20.index, fontsize=8)
ax.set_xlabel("Share of total gain (%)")
ax.set_title("Top-20 features by XGBoost gain (full-train Cox model, v3 design)")
fig.tight_layout()
plt.show()
'''))

cells.append(md("""## 8 · Notes, validation evidence and rejected ideas

- **Repeated CV** (5 folds × 5 seeds; `src/exp_v3_blend.py`): the honest estimate of the final stack is
  reported there (mean ± SD of pooled OOF Harrell C, plus the trial-proxy slice). Single-seed CV numbers
  are optimistic by roughly 0.005–0.01, which is why the repeated estimate is the one quoted in the report.
- **No early stopping on the validation fold**: it would bias the out-of-fold estimate. Rounds are fixed
  from tuning; final predictions are bagged over folds and seeds.
- **CatBoost SurvivalAft** needs interval labels `[t, t]` for events and `[t, -1]` for censored — using an
  event indicator `[t, e]` gives ~0.50 (a common mistake). With the right labels it is competitive and is
  included when the library is available (it is on the Kaggle offline image, v1.2.10).
- **Zero-dependency L2 Cox** (Breslow partial likelihood, analytic gradient, L-BFGS-B) was implemented
  (`src/cox_l2.py`) but is too slow (~13 s/fold) and scored only ≈0.60 OOF → not used.
- **LightGBM IPCW binary classifiers** at 1/2/3 years scored 0.6159 combined (seed 42) — below the
  boosting survival models, not included.
- **scikit-survival models (RSF, Coxnet)** are reinstated via the public wheel dataset
  `sanyaoluameye/sksurv-028-sklearn-191-cp313` (sksurv 0.28 + sklearn 1.9.1 + narwhals). RSF adds real
  diversity: the 5-model blend beats the 3-model blend by +0.0035 full and +0.005 proxy in repeated CV.
- **PyTorch** is present on the Kaggle image (2.11.0+cpu) but not in the local environment, so the
  pairwise-concordance / discrete-time MLP was not implemented/validated — open item.
- The **trial-proxy slice** (META=1, ECOG≤1, complete receptor records) consistently scores ~0.01–0.02
  below the full OOF — a caution flag for `STUDYTYPE = 1` generalisation.
- Code and full reports: https://github.com/ameye/kaggle-novartis-breastcancer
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

script = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
(ROOT / "notebooks" / "_smoke_test_v3.py").write_text(script)
print("wrote smoke-test script")
