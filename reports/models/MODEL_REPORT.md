# Modelling report — round 1

## CV results (train, STUDYTYPE = 2, n = 1,146, 606 events)

5-fold stratified on (event × follow-up-time quartile), fixed seed 42. Pooled out-of-fold
Harrell's C-index (the competition metric within the single training stratum). Fold SD across
the 5 folds in brackets.

| model                         |   cv_c_index |   fold_mean |   fold_sd | notes                                    |
|:------------------------------|-------------:|------------:|----------:|:-----------------------------------------|
| blend_coxnet+xgb_cox+rsf+gbsa |       0.6221 |      0.6227 |    0.0278 | rank average                             |
| gbsa                          |       0.6213 |      0.6229 |    0.0312 | 150 comps, lr .05, depth 2               |
| blend_coxnet+xgb_cox+rsf      |       0.6191 |      0.6192 |    0.0276 | rank average                             |
| xgb_cox                       |       0.6128 |      0.6124 |    0.0217 | eta .03, depth 3, 400 rounds             |
| xgb_aft                       |       0.6122 |      0.6133 |    0.0201 | eta .03, depth 3, 400 rounds             |
| rsf                           |       0.6081 |      0.6099 |    0.0305 | 400 trees, leaf 15                       |
| coxnet                        |       0.5994 |      0.6045 |    0.0274 | l1_ratio=0.5, inner-CV alpha             |
| single_prior                  |       0.5735 |      0.5742 |    0.0233 | PM_first_start_day, no-prior=lowest risk |

![CV comparison](cv_comparison.png)

## Setup

- Features: `src/build_features.py` (558 engineered) → drop 71 train-constant columns → one-hot
  6 baseline categoricals (`ETHNIC`, `AGEGROUP`, `STAGEINIT`, `STAGEBSL`, `HISTGRAD`, `MENOSTAT`,
  each with an explicit missing level) → **519 design columns**.
- Preprocessing inside each fold: median imputation for linear/tree-library models; missing
  indicators are not added (the structural-missingness indicators `has_*`, `SAECOUNT`,
  `has_prior` etc. already encode absence).
- Coxnet: `l1_ratio=0.5`, alpha chosen by inner 3-fold CV per outer fold (no leakage).
- RSF: 400 trees, `min_samples_leaf=15`, `max_features='sqrt'`.
- GBSA: 150 components, lr 0.05, depth 2, subsample 0.7.
- XGB-Cox: `survival:cox`, eta 0.03, depth 3, colsample 0.4, min_child_weight 10, 400 rounds.
- XGB-AFT: `survival:aft` same params, risk = −predicted time.
- Blends: rank-average of OOF predictions.

## Reading the results

- The single strongest hand-built feature (prior-therapy timing, no-prior = lowest risk) already
  gives 0.5735 — consistent with the EDA.
- Every multivariate model beats it; the signal is distributed over many weak features.
- GBSA is the best single model (0.6213); the 4-model blend (Coxnet + RSF + GBSA + XGB-Cox)
  reaches 0.6221. Differences of ≤0.01 are inside fold noise (SD ≈ 0.03), so the blend is
  preferred for robustness rather than point gain.
- Fold 4 is consistently the weakest (0.58–0.60), suggesting a subpopulation in that fold
  (likely the late-censored/long-follow-up strata) is harder; improvements should focus on
  calibration of long-follow-up patients.

## Submission (Kaggle Code Competition)

- Kaggle CPU image has **no scikit-survival** and code-competition kernels have no internet;
  the submission kernel therefore uses the two XGBoost models only (rank blend, local CV 0.6150).
- Kernel: https://www.kaggle.com/code/sanyaoluameye/novartis-breast-cancer-eda-survival-blend
  (version 3, source: `kaggle_kernel/novartis_blend.py`, metadata `kaggle_kernel/kernel-metadata.json`).
- Submission ref 60080487 — **public leaderboard 0.670** (top of public LB ≈ 0.71 at submission time).
  Public LB is 35% of the hidden test, so treat 0.67 as noisy but encouraging: the hidden test's
  STUDYTYPE = 1 stratum and its different feature availability evidently score better than
  the training-stratum CV.
- 2 submissions remaining today (limit resets daily).

## Next steps (prioritised)

1. **Bring the 5-model blend onto Kaggle** — either upload the sksurv wheel + a compatible
   scikit-learn wheel as a private dataset and pip-install locally, or re-implement the best
   components with available libraries (CatBoost `Cox`/`SurvivalAft` is in the Kaggle image;
   XGBoost is there). Expected CV gain 0.615 → 0.622.
2. **Tune GBSA and XGB** (learning rate / depth / subsample / colsample / rounds, early stopping
   with inner splits) — the most direct gains are likely 0.005–0.010.
3. **Feature work around the strongest axis**: prior-therapy timing and regimen count; maybe
   interaction between prior therapy and METALOC4/receptor status. Add summary features for
   CMATC top classes, SAE/CTC counts.
4. **STUDYTYPE = 1 robustness**: hidden test activates 60 train-constant columns (already
   dropped) and misses ECG QRS/PR; check features that are train-only or always missing for
   STUDYTYPE=1 do not dominate the model (feature importance audit).
5. **Stack/calibrate**: blend weights via CV, consider a Cox model on OOF ranks, and quantile/
   isotonic remapping is not needed for C-index (invariant to monotone transforms).
6. **Public notebook write-up** for the competition (code + method + findings) — the
   reproducibility artifact.
