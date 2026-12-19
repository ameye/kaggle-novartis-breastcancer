# Novartis — Breast Cancer Progression Prediction

Kaggle Featured Code Competition (Dec 2026 – Mar 2027).
Predict relative progression risk from a patient's history plus the first 99 days of
treatment (Day-99 landmark, `PROGRESSDAY > 99`), spanning an observational registry
(STUDYTYPE = 2) and an interventional trial (STUDYTYPE = 1).

Metric: **Domain-Stratified Harrell's Concordance Index** — Harrell's C computed within
each STUDYTYPE stratum and averaged 50/50. Higher `prediction` = higher progression risk.

## Data (downloaded, gitignored — competition licence)

- `data/train.csv` — 1,146 patients × 295 cols (291 features + ID + targets + STUDYTYPE)
- `data/test.csv` — 6-patient placeholder (3 per STUDYTYPE); replaced at rerun by ~920 patients
- `data/{train,test}/{VS,ECOG,ECG,QS1,QS2,PriorMED,PriorRAD,PriorSUR}.csv` — longitudinal /
  prior-therapy tables, records through Day 99 only
- `data/sample_submission.csv`

## Layout

- `src/metrics.py` — exact competition metric (verified to machine precision vs
  `lifelines.utils.concordance_index`)
- `src/build_features.py` — patient-level feature builder (558 features) for train and test,
  identical code path so column order cannot drift
- `src/eda.py` — full EDA (11 figures, 8 tables, `reports/eda/summary.json`)
- `src/report.py` — builds the self-contained HTML + Markdown EDA report
- `src/cv.py` — 5-fold stratified CV (event × follow-up quartile)
- `src/common.py` — shared paths, seeds, rank/z-score helpers, trial-proxy mask, repeated-CV OOF + blend helpers
- `src/models.py` — shared model fitters (XGB-Cox/AFT, CatBoost SurvivalAft, RSF, Coxnet, GBSA); one signature
  `fn(X_tr, t_tr, e_tr, X_va) -> risk`, CatBoost/scikit-survival imported lazily
- `tests/` — pytest suite (metric vs lifelines, CV folds, helpers, fitters; real-data tests skip without `data/`)
- `src/tune.py` — Optuna search for one model family (`python src/tune.py rsf --trials 30`): objective is
  mean − 0.5·SD of repeated-CV C over 3 seeds, defaults enqueued as trial 0, then best vs defaults re-scored on 5
  unseen seeds; writes `reports/models/tune_<model>.json`
- `src/tracking.py` — optional MLflow logging (local SQLite store; no-op if MLflow is missing)
- `src/run_models.py` — CV benchmark: Coxnet, RSF, GBSA, XGB-Cox, XGB-AFT, blends
- `src/model_report.py` — `reports/models/MODEL_REPORT.md` + `cv_comparison.png`
- `src/predict.py` — trains the CV-best 5-model blend on all train, writes `submission.csv`
- `src/make_kernel.py` — generates the Kaggle Code Competition script + metadata
- `kaggle_kernel/novartis_blend.py`, `kaggle_kernel/kernel-metadata.json` — submitted kernel
- `src/exp_v2.py`, `src/exp_catboost.py` — round-2 experiments: v2 features, XGB grid search, shift-stress
  masking, importance audit, CatBoost test
- `src/design_v3.py` — v3 design: hygiene, clinical/physiological blocks, QRS/PR drop, ordinal copies
- `src/cox_l2.py` — zero-dependency L2 Cox (Breslow, analytic gradient; benchmarked, not adopted: slow/weak)
- `src/exp_v3.py`, `src/exp_v3_models.py`, `src/exp_v3_blend.py`, `src/exp_v3_cat.py` — round-3 repeated-CV
  harness (5 seeds × 5 folds + trial-proxy slice), feature ablations, model-family screen, blend comparison
- `src/smoke_synthetic_test.py` — end-to-end 900-row synthetic hidden-test smoke test (40/60 STUDYTYPE)
- `notebooks/novartis_breastcancer_v5.ipynb` — **current upload-ready notebook** (v4 with Optuna-tuned parameters;
  Kaggle push folder `kaggle_notebook_v5/`, id `sanyaoluameye/novartis-notebook-v5`). v4 is the last submitted
  version (public LB 0.69). v5 was made by editing the v4 notebook directly, so `src/make_notebook_v3.py` still
  regenerates v4 only.
- `notebooks/novartis_breastcancer_v3.ipynb` — earlier notebook (EDA + v3 features + tuned
  XGB-Cox/XGB-AFT + CatBoost SurvivalAft + bagged predictions + within-STUDYTYPE z-score blend)
- `reports/models/ROUND3_CHANGELOG.md` — what was implemented/rejected from the method note, with numbers
- `src/make_notebook.py` — builds the uploadable .ipynb from the project sources
- `notebooks/novartis_breastcancer_xgb_blend.ipynb` — **upload-ready notebook** (self-contained: EDA
  section, feature builder + v2 features, 5-fold CV check, shift-mask check, tuned XGB-Cox + XGB-AFT blend,
  importance audit, `submission.csv`). Verified on Kaggle:
  https://www.kaggle.com/code/sanyaoluameye/novartis-notebook-xgb-blend
- `scripts/download_data.sh` — fetch + unpack competition data (kaggle CLI OAuth)
- `reports/NOVARTIS_REPORT.html` / `.pdf` — merged EDA + modelling report (open the HTML; PDF for download)
- `reports/NOVARTIS_REPORT.md` — Markdown summary
- `reports/eda/figures/`, `reports/eda/tables/` — EDA outputs
- `reports/models/` — CV results, OOF predictions, model report

## Headline EDA findings

- 606/1,146 patients progress (52.9%); KM median PFS 1,108 days; follow-up 100–2,515 days.
- Train is STUDYTYPE = 2 only; hidden test is ~574 (STUDYTYPE 2) + ~346 (STUDYTYPE 1).
- 60 train columns are all-zero (incl. THERAPY5 + 59 alias columns); 4 turn non-zero in the
  placeholder — drop train-constant columns from the feature matrix.
- Missingness is structural: SAE 86.3%, CTC 67.6%, MH 19.9%, AEACNRIB 54.2% (blank = no event).
- Univariate signal is weak: median Harrell C 0.509; best feature 0.603 (timing of prior
  systemic therapy), then METALOC4 0.567, AGEGROUP 0.554.
- Early-window ECOG worsening (8.5% of patients) is high-yield: 68% progress vs 51%.

## Modelling results (5-fold CV, pooled OOF Harrell C, same folds)

Round 2 (v2 features + tuned XGB, submitted notebook):

| variant | CV C-index |
|---|---|
| **rank blend (tuned XGB-Cox + tuned XGB-AFT, v2 features)** | **0.6249** |
| shift-masked blend (24 QRS/PR features set to NaN) | 0.6271 |
| XGB-Cox, v2 + tuned | 0.6226 |
| XGB-AFT, v2 + tuned | 0.6224 |
| XGB-Cox, v2 features, round-1 params | 0.6183 |
| XGB-AFT, v2 features, round-1 params | 0.6142 |

Round 1 (all models; 5-model blend): blend 0.6221 · GBSA 0.6213 · XGB-Cox 0.6128 · XGB-AFT 0.6122 ·
RSF 0.6081 · Coxnet 0.5994 · single prior-therapy timing 0.5735. CatBoost SurvivalAft: 0.50 (dropped).

Full detail: `reports/models/MODEL_REPORT.md`.

**Kaggle submissions**: notebook with EDA + round-2 tuned blend — public LB **0.680** (ref 60102525,
19 Dec 2026): https://www.kaggle.com/code/sanyaoluameye/novartis-notebook-xgb-blend . Earlier script
kernel (round-1 models) — public LB 0.670 (ref 60080487):
https://www.kaggle.com/code/sanyaoluameye/novartis-breast-cancer-eda-survival-blend . Top of public LB ≈ 0.71.

## Environment

python3.13 venv at `/opt/data/venv-kaggle` (see `requirements.txt`). Run with
`env -u PYTHONPATH /opt/data/venv-kaggle/bin/python ...` — the shell's `PYTHONPATH` points at a
different interpreter's site-packages.

```bash
env -u PYTHONPATH /opt/data/venv-kaggle/bin/python src/eda.py
env -u PYTHONPATH /opt/data/venv-kaggle/bin/python src/report.py
env -u PYTHONPATH /opt/data/venv-kaggle/bin/python src/run_models.py
env -u PYTHONPATH /opt/data/venv-kaggle/bin/python src/model_report.py
env -u PYTHONPATH /opt/data/venv-kaggle/bin/python src/predict.py
env -u PYTHONPATH /opt/data/venv-kaggle/bin/python src/make_kernel.py
```

Windows alternative (uv, Python 3.13). Keep the venv **outside OneDrive** — synced folders lock files and
break installs (`os error 5/396`); use `UV_LINK_MODE=copy` if hardlinking fails:

```powershell
uv venv C:\Users\<you>\venvs\novartis --python 3.13
$env:UV_LINK_MODE='copy'
uv pip install --python C:\Users\<you>\venvs\novartis\Scripts\python.exe -r requirements.txt pytest
C:\Users\<you>\venvs\novartis\Scripts\python.exe -m pytest -q
```

Experiment tracking: set `NOVARTIS_TRACKING_DIR` to a folder outside OneDrive, run `src/tune.py`, then
`mlflow ui --backend-store-uri sqlite:///<that folder>/mlflow.db`.


## Round 3 — repeated-CV results (5 seeds × 5 folds; pooled OOF Harrell C)

Trial-proxy slice = META==1 & baseline ECOG≤1 & complete receptor records (n=818, 453 events), QRS/PR dropped.

| model / blend | full OOF C (mean ± SD) | trial-proxy OOF C (mean ± SD) |
|---|---|---|
| **XGB-Cox + XGB-AFT + CatBoost + RSF + Coxnet, equal rank blend (v4)** | **0.6295 ± 0.0038** | **0.6168 ± 0.0028** |
| same, rank-average blend | 0.6254 ± 0.0056 | 0.6109 ± 0.0038 |
| CatBoost SurvivalAft (interval labels) | 0.6231 ± 0.0065 | 0.6091 ± 0.0075 |
| XGB-AFT | 0.6205 ± 0.0055 | 0.6097 ± 0.0044 |
| XGB-Cox + XGB-AFT | 0.6203 ± 0.0053 | 0.6070 ± 0.0043 |
| XGB-Cox | 0.6149 ± 0.0065 | 0.5973 ± 0.0048 |

Fixed in round 3: ECOG sort before aggregation; prior-therapy count zero-fill after train/test alignment;
24 ECG QRS/PR features dropped permanently; physiological winsorisation; HISTGRAD 99→NaN; ordinal copies;
uncoded-event residuals; time-weighted AUC features; CatBoost SurvivalAft with proper interval labels;
bagged predictions; within-STUDYTYPE z-score blending.

Rejected on evidence: dropping visit-schedule features (hurts full and proxy), pruning <8-active columns
(hurts), AFT distribution variants, LightGBM IPCW binary models, L2 Cox (slow, 0.597), CatBoost Cox (0.60).
Not implemented: PyTorch pairwise/discrete-time MLP (no local torch to validate; torch 2.11.0+cpu exists on
Kaggle). Early stopping on the scored validation fold deliberately not used (biased OOF); fixed 800 rounds.

Kaggle notebook v3: https://www.kaggle.com/code/sanyaoluameye/novartis-notebook-v3 — COMPLETE; submission ref
60106005 scored **public LB 0.69** (v2 0.68, v1 0.67).

Round 4 adds scikit-survival RSF (0.6182) + Coxnet via a public offline wheel dataset
(`sanyaoluameye/sksurv-028-sklearn-191-cp313`) — the 5-model rank blend lifts full OOF C 0.6260 → 0.6295
and trial-proxy 0.6120 → 0.6168 in repeated CV. Notebook v4: `notebooks/novartis_breastcancer_v4.ipynb`.

Full details and numbers: `reports/models/ROUND3_CHANGELOG.md`.

## Round 5 — Optuna tuning (`src/tune.py`, tracked with MLflow)

Per-model search (25–30 trials, objective = mean − 0.5·SD of pooled OOF C over seeds 42/7/2025), then
best-vs-defaults on 5 **unseen** seeds (101, 314, 11, 29, 53), full OOF / trial-proxy slice:

| model | defaults | tuned | Δ full | Δ proxy |
|---|---|---|---|---|
| Coxnet (l1 0.11, alpha floor 0.097) | 0.5961 | 0.6207 | +0.0246 | +0.0269 |
| XGB-Cox (depth 2, colsample .085, mcw 37, 300 rounds) | 0.6147 | 0.6247 | +0.0100 | +0.0197 |
| CatBoost (depth 6, lr .031, l2 4.2, 350 it) | 0.6218 | 0.6236 | +0.0018 | +0.0016 |
| XGB-AFT (colsample .055, mcw 10.7, 500 rounds) | 0.6207 | 0.6226 | +0.0019 | +0.0016 |
| RSF (leaf 35, 10% features) | 0.6174 | 0.6193 | +0.0019 | +0.0046 |
| **5-model rank blend** | **0.6297 ± 0.0050** | **0.6331 ± 0.0043** | **+0.0035** | **+0.0065** |

The blend gain is positive on every unseen seed (+0.0017 to +0.0051). All seeds share the same 1,146 patients,
so this guards against split noise, not against overfitting the data; the public leaderboard may not show it.
Per-model results and parameters: `reports/models/tune_*.json`; notebook v5 uses them.
