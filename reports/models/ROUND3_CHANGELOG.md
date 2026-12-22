# Round 3 changelog — implementing the method note

Scope: went through the 9.2 KB method note line by line, implemented what was relevant and sound on
this dataset (n = 1,146, 606 events, STUDYTYPE = 2 only), rejected what the data did not support,
and kept the offline Kaggle constraint (no internet, dynamic test size).

Primary evaluation from now on: **5 seeds × 5-fold repeated stratified CV** (folds stratified on
event × follow-up-time quartile) with **pooled OOF Harrell's C** (mean ± SD across seeds) and the
**trial-proxy slice** (META == 1 & baseline ECOG ≤ 1 & complete receptor records; n = 818, 453 events)
with ECG QRS/PR features removed from the design (always missing for STUDYTYPE = 1).

---

## 1. Phase 1 — pipeline fixes (all implemented)

| # | Item | Status / evidence |
|---|---|---|
| 1 | `_ecog_features()` sort by `[USUBJID, ECOGDAY]` before first/last/change/worsened | **Fixed** (input file already sorted, so no numerical change, but now deterministic) |
| 2 | zero-fill prior-therapy count columns **after** train/test column alignment | **Fixed** — the placeholder test set lacked some `PM_*_n`/`PR_*_n` categories, which became `NaN` on reindex; now 0.0 for counts (`PM_*_n`, `PR_*_n`, `PS_*_n`, `*_any*`, uncoded residuals) in train and test |
| 3 | drop all 24 `QRSINTERV` / `PRINTERV` features permanently | **Done** — dropped in design (`drop_qrs_pr=True`); masking check earlier showed no loss (0.6249 → 0.6271 seed 42), now removed everywhere |
| 4 | hygiene: clip physiology before aggregation; sentinel mapping; preserve ordinal copies; uncoded-event residuals; (plus) time-weighted AUC features | **Done** — clip QTcF 300–600, RR 300–2000, SBP 60–260, DBP 30–160, HR 30–200; `HISTGRAD 99 → NaN` (11 patients). **Caveat:** ETHNIC 97/98 are legitimate categories (`Unknown`/`Other`) and were kept; STAGE has no 97–99 values. Ordinal copies (`AGEGROUP_ord`, `STAGEINIT_ord`, `STAGEBSL_ord`, `HISTGRAD_ord`) kept next to the one-hots. Uncoded residuals added: `SAE_uncoded_n` (21 patients > 0), `CTC_uncoded_n` (5), `MH_uncoded_n` (1). AUC/trapezoidal means added for weight, SBP, HR, QTcF, ECOG, QLQ-C30 SCORE1/SCORE3 (7 features) |
| 5 | CV-bagging + early stopping | **Bagging done** — final predictions average models trained on folds × seeds. **Early stopping deliberately NOT used on the scored validation fold** (it biases the OOF C-index upwards); rounds are fixed at the tuned 800 and validated by CV. Early stopping via an inner split was not added (no measurable need: tree count 800 is already in the flat region) |
| 6 | within-STUDYTYPE blending at inference (stratum size ≥ 20, fallback global) | **Done** — final blend z-scores each model's test prediction inside each STUDYTYPE stratum and averages; 6-row placeholder (3/3) falls back to global z-scores |

---

## 2. Phase 2 — feature blocks: ablations (screen, seed 42, 5 folds; full_v3 = final config)

| Feature configuration | XGB-Cox full / proxy | XGB-AFT full / proxy | Decision |
|---|---|---|---|
| v2 base (QRS/PR dropped) | 0.6181 / 0.6018 | 0.6247 / 0.6146 | baseline |
| + ordinal copies | 0.6189 / 0.6009 | 0.6247 / 0.6144 | keep (no cost) |
| + clinical block | 0.6170 / 0.6012 | 0.6263 / 0.6160 | keep |
| + physiological block | 0.6190 / 0.5995 | 0.6253 / 0.6153 | keep |
| **full_v3 (clinical + physio + ordinal)** | **0.6215 / 0.6057** | **0.6262 / 0.6152** | **chosen** |
| full_v3 − schedule features (`has_*`, `*_n`, `*_lastday`, `*_since_last`, `n_missing_row`) | 0.6180 / 0.6020 | 0.6191 / 0.6098 | **rejected** — hurts full AND trial-proxy |
| full_v3 − schedule − prune <8-active cols | 0.6171 / 0.5999 | 0.6184 / 0.6095 | **rejected** |
| full_v3 − prune <8-active cols | 0.6155 / 0.5958 | 0.6218 / 0.6093 | **rejected** |

- Clinical block: de novo Stage IV flag, diagnosis/surgery→therapy gaps, adjuvant endocrine-resistance flag,
  fulvestrant/NSAI × prior-therapy interactions, METALOC4 interactions, 3-receptor phenotype tuple.
- Physiological block: BMI (base/last/change/%change), shock index, pulse pressure, MAP, QTcF delta &
  hold flags (≥30/≥60 ms), EORTC MID ≥10-point flags, symptom/function ratio, frailty score.
- Sparse-block Ridge-Cox compression was **not implemented**: the zero-dependency L2 Cox (Phase 3.4) proved
  too slow for nested use (13 s/fold) and weak (0.597 OOF), and IPCW/LGBM variants below were also weaker.
- Evidence level caveat: the screen above is 1 seed (seed 42). The chosen finalist was then confirmed with
  5 seeds × 5 folds; the feature *additions* themselves were not re-run under 5×5 (runtime), so their
  size (~+0.003) is within seed SD — treated as a small, safe gain rather than a certain one.

---

## 3. Phase 3 — model families (same folds; screen seed 42 unless stated)

| Family | Full OOF C (seed 42) | Notes |
|---|---|---|
| XGB-AFT (tuned) | 0.6262 | best single at screen; **0.6205 ± 0.0055** over 5×5 |
| XGB-Cox (tuned) | 0.6215 | **0.6149 ± 0.0065** over 5×5 |
| CatBoost `SurvivalAft` interval labels `[t, t]`/`[t, -1]`, Normal | 0.6183 | **0.6231 ± 0.0065** over 5×5 — **kept** |
| CatBoost `SurvivalAft` Logistic | 0.6024 | rejected |
| CatBoost `Cox` signed labels | 0.5994 (2-fold) | weaker; not kept |
| XGB-AFT `aft_loss_distribution` normal s0.5 / s1.5 | 0.6224 / 0.6206 | no gain over tuned base |
| XGB-AFT logistic s1.0 / s2.0 | 0.6208 / 0.6048 | rejected |
| XGB-AFT extreme s1.0 / s2.0 | 0.6203 / 0.6177 | rejected |
| LightGBM IPCW binary @ 1y / 2y / 3y | 0.5994 / 0.5970 / 0.6094 (mean 0.6159) | below boosting survival; not kept |
| Zero-dependency L2 Cox (Breslow, L-BFGS-B, analytic grad) | 0.5968 (5-fold, l2=30) | implemented in `src/cox_l2.py`; ~13 s/fold → too slow + weak; not kept |
| PyTorch pairwise-concordance / discrete-time MLP | — | **not implemented**: no local torch to validate (torch 2.11.0+cpu exists on Kaggle image); open item |

CatBoost `SurvivalAft` needs **interval labels** (`[t, t]` events, `[t, -1]` censored) — the naive
`[t, event]` label gives ~0.50. With the correct encoding it is strong (0.6231 repeated CV) and adds
real diversity to the blend.

---

## 4. Phase 4 — blending (5 seeds × 5 folds, honest estimates)

| Model / blend | Full OOF C (mean ± SD) | Trial-proxy OOF C (mean ± SD) |
|---|---|---|
| **XGB-Cox + XGB-AFT + CatBoost-AFT, z-score equal blend** | **0.6260 ± 0.0052** | **0.6120 ± 0.0036** |
| same, rank-average equal blend | 0.6254 ± 0.0056 | 0.6109 ± 0.0038 |
| CatBoost SurvivalAft alone | 0.6231 ± 0.0065 | 0.6091 ± 0.0075 |
| XGB-AFT alone | 0.6205 ± 0.0055 | 0.6097 ± 0.0044 |
| XGB-Cox + XGB-AFT z-score | 0.6203 ± 0.0053 | 0.6070 ± 0.0043 |
| XGB-Cox alone | 0.6149 ± 0.0065 | 0.5973 ± 0.0048 |

- z-score averaging beat rank averaging slightly (0.6260 vs 0.6254) and won on the proxy too → adopted.
- Weighted blends (AFT-heavy 50–70%) did not beat equal weights → keep equal weights (no weight overfitting).
- **Within-STUDYTYPE handling:** train is 100% STUDYTYPE = 2, so repeated CV cannot measure between-stratum
  effects; the final inference applies the z-score blend separately inside each STUDYTYPE stratum.
- **Trial-proxy slice is consistently 0.012–0.018 below full OOF** (notably for XGB-Cox, 0.597 vs 0.615):
  a caution for STUDYTYPE = 1 generalisation that train-only CV cannot resolve. `STUDYTYPE = 1` labels are
  not available, so the proxy (META=1, ECOG≤1, complete receptors) remains a crude surrogate.

Single-seed numbers (round 2, e.g. 0.6249) should be read with ±0.005–0.01 spread; the 5×5 repeated-CV
numbers above are the ones to trust. Full result files: `exp_v3_screen.csv`, `exp_v3_finalists.csv`,
`exp_v3_models.csv`, `exp_v3_blend.csv`, `exp_v3_oof_seeds.npz`, `exp_v3_oof_rank_corr.csv`.

---

## 5. End-to-end synthetic smoke test (Phase 4.4)

`src/smoke_synthetic_test.py`: 900 synthetic test patients drawn from train, 40% STUDYTYPE = 1 /
60% STUDYTYPE = 2, ECG QRS/PR set to NaN and the 60 train-zero columns activated for STUDYTYPE = 1,
`sample_submission.csv` regenerated. Result: **PASS** — 900 rows, exact alignment, all finite,
non-degenerate variance inside both strata (sd 0.283 vs 0.284), runtime 48.8 s on this 3-core box.
The 6-row placeholder path is covered by the notebook smoke test.

---

## 6. Notebook / kernel regeneration (Phase 4.3)

- New notebook: `notebooks/novartis_breastcancer_v3.ipynb` (generator `src/make_notebook_v3.py`):
  keeps the v2 EDA sections, adds the updated feature builder + v3 blocks, QRS/PR drop, ordinal copies,
  receptor phenotype, CatBoost SurvivalAft (auto-detected; present on Kaggle image v1.2.10), z-score blend,
  bagged final predictions (2 seeds × 5 folds XGB, 1 seed × 5 folds CatBoost), within-STUDYTYPE z-score
  blending, updated importance audit and notes.
- `src/make_kernel.py` now builds the script kernel from the v3 notebook's code cells, keeping the two
  artefacts in sync.
- Earlier v2 notebook is kept for history (`notebooks/novartis_breastcancer_xgb_blend.ipynb`).

## 7. Files added/changed

- fixed: `src/build_features.py` (ECOG sort, clipping, sentinels, zero-fill after alignment, AUC,
  uncoded residuals)
- new: `src/design_v3.py`, `src/cox_l2.py`, `src/exp_v3.py`, `src/exp_v3_models.py`, `src/exp_v3_blend.py`,
  `src/exp_v3_cat.py`, `src/smoke_synthetic_test.py`, `src/make_notebook_v3.py`,
  `notebooks/novartis_breastcancer_v3.ipynb`, result CSVs/logs under `reports/models/`

---

## 8. Kaggle verification of notebook v3

- `notebooks/novartis_breastcancer_v3.ipynb` pushed as kernel `sanyaoluameye/novartis-notebook-v3` (Internet Off,
  offline image has xgboost 3.4.1, catboost 1.2.10, lightgbm 4.6.0, torch 2.11.0+cpu) — ran **COMPLETE**.
- Kaggle seed-42 CV: XGB-Cox 0.6203, XGB-AFT 0.6243, CatBoost-AFT 0.6189, equal z-score blend 0.6274.
- Submission ref **60106005** → **public LB 0.69** (v2 was 0.68, v1 was 0.67). 2 submissions remaining today.

---

## 9. Round 4 — reinstate scikit-survival models via offline wheels (blend +0.0035)

- The Kaggle offline image ships scikit-learn 1.6.1, which scikit-survival 0.28 cannot import
  (`sklearn.ensemble._bootstrap` was removed). Fixed by publishing the three official PyPI wheels as a
  **public dataset** `sanyaoluameye/sksurv-028-sklearn-191-cp313` (sksurv 0.28.0 + scikit-learn 1.9.1 +
  narwhals 2.31.0, cp313 manylinux) and installing them with `pip --no-index --no-deps`. Verified on Kaggle
  (probe kernel `novartis-offline-probe2` v4: **COMPLETE** — sklearn 1.9.1 + sksurv 0.28 coexist with
  xgboost 3.4.1, catboost 1.2.10, lightgbm 4.6.0).
- **Repeated CV (5 × 5) additions:**
  - Random Survival Forest (500 trees, leaf 15): **0.6182 ± 0.0048** full, **0.6116 ± 0.0048** proxy
    (best trial-proxy score of any single model).
  - Coxnet (l1 0.5, inner-CV alpha): 0.5921 ± 0.0051 full, 0.5837 ± 0.0076 proxy.
  - **5-model equal rank blend (XGB-Cox + XGB-AFT + CatBoost + RSF + Coxnet): 0.6295 ± 0.0038 full,
    0.6168 ± 0.0028 proxy** — beats the 3-model blend (0.6260 / 0.6120) on both. z-score variant 0.6293/0.6160.
- **Rejected in round 4:** GBSA (0.6208; highly correlated with XGBoost, no blend gain — +gbsa150 gave
  0.6285 < +rsf 0.6308 at seed 42), L2 Cox (slow/weak), LightGBM IPCW.
- Notebook v4 (`notebooks/novartis_breastcancer_v4.ipynb`, generator `src/make_notebook_v3.py`, 35 cells):
  offline-install cell + RSF/Coxnet models + 5-model within-STUDYTYPE rank blend. Kernel `sanyaoluameye/novartis-notebook-v4` v2 (install-before-import fixed) ran COMPLETE on Kaggle —
  5-model seed-42 blend 0.6322 — and scored **public LB 0.69** (unchanged from v3: the +0.0035 CV gain is
  within public-LB noise; the private LB will decide). Submission ref below.

---

## 10. Round 5 — Optuna-tuned hyperparameters (external edit, validated + submitted here)

- Tuned each family on seed-averaged OOF C (objective = mean − 0.5·SD over search seeds {42,7,2025}), defaults
  enqueued as trial 0, then **confirmed on unseen seeds {101,314,11,29,53}** (the number that counts).
- Per-model confirm deltas (full / trial-proxy): xgb_cox **+0.010 / +0.0197**, coxnet **+0.0246 / +0.0269**,
  rsf +0.0019/+0.0046, xgb_aft +0.0019/+0.0016, cat_aft +0.0018/+0.0016.
- **5-model equal rank blend, unseen confirm seeds: 0.6331 ± 0.0043 full / 0.6225 ± 0.0033 proxy** vs defaults
  0.6297 / 0.6160 — beats v4 on every confirm seed. Seed-42 local smoke 0.6392; Kaggle v5 COMPLETE 0.6390
  (xgb_cox 0.6251, xgb_aft 0.6304, cat_aft 0.6298, rsf 0.6220, coxnet 0.6339).
- Notable: tuned coxnet (l1_ratio 0.113, alpha_min_ratio 0.0966) goes 0.593 → 0.634 seed-42 — now the strongest
  single model. Tuned xgb_cox (depth 2, colsample 0.085, mcw 37, λ 0.885, 300 rounds) lifts proxy +0.0197.
- 26 tests pass (tests/: metrics/cv/models/tune; real-data test included). Notebook v5 is offline-safe:
  no optuna/mlflow at runtime; tuned values are hardcoded constants; sksurv wheel install cell retained.
- **Submission: blocked today by the 3/day cap (all three used). Auto-submit scheduled 00:05 UTC via cron
  job 9f52e53ec397.**


---

## 11. MLP assessment (round 5+) — built, validated, rejected

- Installed CPU torch (2.16.0+cpu) locally; built `src/exp_v5_mlp.py` with two leak-safe variants on the
  581-col design (impute+standardise inside fold, inner-holdout early stopping):
  - **Cox-MLP** (Breslow partial likelihood): seed-42 full **0.5662** / proxy 0.5419 — overfits badly.
  - **Discrete-time MLP** (softmax over 8 event-time bins, censored-aware NLL): full **0.6096** / proxy 0.6034.
- Seed-42 6-model blend check (`src/exp_v5_mlp_blend42.py`): 5-model tuned blend **0.6392 / 0.6265** →
  +cox_mlp 0.6370/0.6213 (hurts), +disc_mlp 0.6391/0.6274 (proxy +0.0009, noise), +both 0.6374/0.6232 (hurts).
- **Verdict: raw-feature MLPs do not add value.** With n=1,146 and 581 mostly-weak features, the tuned
  XGB/CatBoost/RSF/Coxnet stack already saturates the learnable signal; an MLP on the same features overfits
  without adding a distinct inductive bias the blend can exploit. Not adopted; notebook unchanged (v5).
- Remaining high-EV levers (in order): (1) trial-stratum specialisation (train a member on the trial-proxy
  subset / weight toward trial-like patients) to attack the unmeasured STUDYTYPE=1 half; (2) learning-to-rank
  tree objectives (XGB rank:pairwise / LightGBM lambdarank) that optimise the C-index ordering directly;
  (3) learned stacking of the 5 OOFs; (4) 5-seed bagging for every member. A pairwise-concordance MLP is the
  last MLP variant worth a single cheap shot, but expected value is low given the two MLPs above both landed
  below every tree model.


---

## 12. Trial-stratum specialisation (round 6) — rejected

- Hypothesis: train each family on the trial-proxy subset (META==1, ECOG<=1, complete receptors, n=818)
  to specialise to the unseen STUDYTYPE=1 distribution, then route ST1 -> proxy-trained, ST2 -> full-trained.
- Seed-42 screen (`src/exp_v6_trial.py`): proxy-trained members are STRICTLY WORSE on the proxy slice than
  full-trained ones — xgb_cox 0.5815 vs 0.6109, xgb_aft 0.5693 vs 0.6160, cat 0.5838 vs 0.6136, rsf 0.5916
  vs 0.6197, coxnet 0.5986 vs 0.6239; blend 0.5950 vs 0.6267. Routing-weight sweep monotonically worsens.
- Interpretation: the proxy slice is intrinsically harder (a specific subpopulation), not a distribution the
  model can specialise to; dropping 1,146->818 loses more signal than it gains focus. Full-trained models
  already transfer better. Rejected; notebook unchanged.


---

## 13. Learning-to-rank + learned stacking (round 6b) — both rejected

- **Learning-to-rank** (`src/exp_v7_rank.py`): per-event queries of permissible pairs, LGBM lambdarank /
  XGB rank:pairwise (comparators subsampled to 60/event). Seed-42: lgb_rank 0.6034/0.5770, xgb_rank
  0.5934/0.5784 — both below every tuned survival model. The pair-ordering signal is already captured by
  the cox/aft likelihood objectives; an explicit rank loss adds nothing. (First run OOM'd at full risk sets;
  fixed with comparator subsampling.)
- **Learned stacking** on the 5 tuned OOFs (leave-one-seed-out on the 5 confirm seeds): logistic(event)
  0.5886 (bad target); ridge(−log t) 0.6335/0.6210; ridge(−rank t) 0.6332/0.6209 vs equal-rank blend
  0.6331/0.6225. Full is flat (+0.0004, noise) and the trial-proxy slice is slightly WORSE (−0.0015).
  Equal-weight rank averaging is effectively optimal for these five members; no learned stacker adopted.

**Net:** with MLP (§11), trial-subset (§12), learning-to-rank and learned stacking all rejected, the
v5 5-model equal-rank blend (0.6331 / 0.6225) is the ceiling for this feature set and model family on
n = 1,146. Remaining gap to the leader (public LB 0.71) is most plausibly public-LB noise/overfit and the
unmeasurable STUDYTYPE=1 half. Anything further needs a qualitatively different lever (external public
breast-cancer survival data as priors — allowed as freely-available external data — or a much deeper
longitudinal feature effort), not more model tweaks.

## §14 · Round 8 — port of 0.71 notebook techniques (20 Dec)

Analysed the top-public 0.71 notebook "What survives a change of study?" (areebbb). Its
registry C (0.6327–0.6431) is statistically identical to ours (0.6331 full / 0.6225 proxy);
the LB gap is the unmeasurable STUDYTYPE=1 side. Ported its three offline-safe techniques
(scipy/sklearn only, no new wheels) and screened on seed-42:

| member (standalone)          | full   | proxy  |
|------------------------------|--------|--------|
| comparable-pair ranker       | 0.6180 | 0.6068 |
| martingale-residual ET       | 0.6240 | 0.6139 |
| censored horizon ensemble    | 0.6227 | 0.6145 |

| blend vs 5-model (0.6392/0.6265) | full   | proxy  | delta        |
|-----------------------------------|--------|--------|--------------|
| +pair                             | 0.6383 | 0.6255 | -9/-10 (e-4) |
| +et_mart                          | 0.6389 | 0.6267 | -3/+2        |
| +horizon                          | 0.6375 | 0.6256 | -17/-9       |
| +all three                        | 0.6379 | 0.6262 | -13/-3       |

**Rejected** — consistent with MLP/rank/stacking: our tuned 5-model ensemble saturates.
Kept the notebook's trial-shift simulation (schedule→constant, recording→Poisson) as a
stronger ST1 stress proxy for future screens (validation only, no model change).

## §15 · Round 9 — trial-shift simulation proxy (20 Dec)

Ported the 0.71 notebook's trial-shift simulation (schedule->constant, recording->Poisson) as a
stress test. `src/exp_v9_shift.py` perturbs 34 schedule-span + 17 recording-count columns only.
Seed-42, tuned 5-model blend (baseline 0.6392 full / 0.6265 proxy):

| screen                    | full   | proxy  | delta        |
|---------------------------|--------|--------|--------------|
| shifted-EVAL (robustness) | 0.6359 | 0.6226 | -33/-39 (e-4)|
| shift-AUG train           | 0.6355 | 0.6237 | -37/-28 (e-4)|

**Findings:** (1) our blend is robust to the simulated observational->trial shift (-0.003, within
5-seed noise) — the follow-up-structure features carry little of the signal, so the 0.71 leader's
trial edge is not follow-up-shift robustness; (2) shift-augmentation is rejected (dilutes signal,
same pattern as exp_v6 trial-subset). The simulation is retained as a stress-test tool only.

## §16 · Rounds 10–11 — compact clinical-panel member (+0.005 full / +0.004 proxy)

External-cohort pretraining (GBSG2 breast-RCT via sksurv, 686 rows) was tested on an aligned
5-feature clinical core (grade/ER/PR/menostat/age). Pooling GBSG2 added NOTHING (cold 0.5762 vs
pooled 0.5769 core solo) — external trial data does not transfer. BUT the experiment revealed a
real, reproducible win: a compact-clinical Coxnet on those 5 features, added as a 6th blend member,
lifts the tuned 5-model blend consistently across all 5 seeds (per-seed deltas +0.0047..+0.0059
full / +0.0032..+0.0045 proxy; mean +0.0052/+0.0037). Richer panels (8/14 cols) have higher solo C
but less diversity and lift the blend less; XGB-Cox overfits the 5 features; GBSA ties Coxnet. This
is the leader's "published clinical panel" insight rediscovered — a pure clinical view decorrelates
from the longitudinal-heavy trees.

ADOPTED: v6 = tuned 5-model blend + P5-Coxnet (grade, ER, PR, menostat, age), equal rank weights.

## §17 · Round 11 submission — v6 lifts public LB to 0.70 (20 Dec)

`novartis-notebook-v6` (kernel v1, ref **60178645**) adds the P5 compact-clinical Coxnet as a 6th
equal-weight blend member. Kaggle kernel OOF blend **0.6452** (v5 was 0.6390, +0.0062); **public LB
0.70** — the first leaderboard movement since v3 (0.67 -> 0.68 -> 0.69 -> **0.70**), one step below
the 0.71 leaders. Confirms the panel-diversity finding transfers to the scored (trial-inclusive)
test set, not just the registry OOF.

## §18 · Round 13 — de-collinearity pruning REJECTED (20 Dec)

Round-12 audit found 291 pairs |r|>0.90 (many perfect) and VIF ~1e12 on 6 features. Pruning 50
perfectly-collinear columns (|r|>0.999, union-find groups) and re-screening the 6-model blend,
seed 42: full 0.6453/0.6312 -> pruned 0.6415/0.6299 (**-0.0038/-0.0013**). Pruning HURTS: with
colsample_bytree 0.055-0.085 each tree sees ~5-8% of features, so redundant copies act as feature
augmentation (more chances to draw a signal). Collinearity is harmless/helpful for a subsampled
tree ensemble; the linear members already regularise it. "Drop collinear features" applies to
unregularised linear models, not here. The collinearity audit is retained in the v6-review notebook
as documentation, not as a change to adopt.

## §19 · Round 14 — prior-therapy trajectory features: borderline, NOT significant (20 Dec)

Added 15 cross-modality trajectory features (tx_first_day/span/since_last, sequencing order + gaps,
latest-line response PM_last_bresp/reas_prog/ongoing, total duration/burden). 5-seed paired deltas:

|                    | full           | proxy          |
|--------------------|----------------|----------------|
| 6-model base       | 0.6380±0.0041  | 0.6261±0.0031  |
| +trajectory        | 0.6396±0.0049  | 0.6278±0.0035  |
| paired delta       | +0.0016        | +0.0018        |

Per-seed full deltas: +0.0090 / +0.0015 / +0.0002 / -0.0004 / -0.0023 (seed-42 inflated); proxy
4/5 positive. Mean positive but t<1 (std 0.004/0.003) — **not significant**, and the seed-42 screen
(+0.0022 proxy) was optimistic. Weak signal vs the panel member (+0.005/+0.004, 5/5 positive).
Held, not adopted; a cleaner feature subset is the only follow-up worth the cost.

## §20 · Round 15 — variable-hygiene (drop imbalance/redundancy) REJECTED (20 Dec)

Audited baseline imbalance + collinearity (STAGEBSL↔META Cramer V 0.978; ETHNIC 96.3% Caucasian n=1
Black; METALOC3/THERAPY4/THERAPY3/RECSTATUS1/3 near-constant). Screened 3 drop-lists (seed 42,
6-model blend = 0.6453/0.6312 full):

| variant  | dropped | cols | full   | proxy  |
|----------|---------|------|--------|--------|
| full     | 0       | 581  | 0.6453 | 0.6312 |
| minimal  | 9 (STAGEBSL) | 572 | 0.6425 | 0.6309 |
| moderate | 17 (+ETHNIC,METALOC3,THERAPY4) | 564 | 0.6429 | 0.6315 |
| aggressive| 20 (+RECSTATUS1/3,THERAPY3) | 561 | 0.6428 | 0.6313 |

All variants DEGRADE full OOF (-0.0024..-0.0028); proxy flat. Dropping even the "obviously
redundant" STAGEBSL loses signal: its non-IV one-hot levels distinguish the 33 non-metastatic
baseline patients (a real low-risk subpopulation), which binary META cannot. The imbalanced
variables carry marginal-but-real signal, and the subsampled trees (colsample 0.055-0.085) handle
sparse categories natively — imbalance does not add noise here. Full 581-design retained.

## §21 · Round 16 — probit-rank blending: marginal (20 Dec)

Leaderboard #1 blends members on norm.ppf(rank) (probit), not raw ranks. Screened on the saved
5-seed 6-model OOFs: probit full 0.6392±0.0046 vs rank01 0.6382±0.0042 (**+0.0009**, 4/5 seeds
positive), proxy 0.6260 vs 0.6262 (**-0.0002**, noise). Marginal full gain, flat proxy — free to
adopt but not a real lever. Held pending the bigger ideas (discrete-hazard member, pairwise-ranker
family, SurvPFN).

## §22 · Round 17 — discrete-time hazard CatBoost member REJECTED (20 Dec)

8-interval discrete-hazard CatBoost (leader #1 technique) on the full 581 design: standalone 0.6304,
but adding it to the 6-model blend gives -0.0006 full / -0.0009 proxy (seed 42). Same features as
the existing members -> no diversity. KEY LESSON: the leader's diversity is FEATURE-SET diversity
(multiple feature engineering pipelines), not model-family diversity on one design. Next lever:
build the domain-invariant "biological" feature set as a separate member.

## §23 · Round 18 — biological feature set + CatBoost-AFT member ADOPTED (20 Dec)

Built the leader #1's domain-invariant "biological" feature set (113 cols: drop schedule/recording/
sparse protocol artifacts; add pulse pressure/shock index/MAP/BMI, liver/bone metastasis grouping,
de-novo vs recurrent, disease-free interval, recency decays, prior-therapy/dx-normalized timing).
A CatBoost-AFT on this set is a genuinely diverse member — 5-seed paired deltas ALL positive:

  6-model 0.6382/0.6262 -> 7-model 0.6420/0.6305 (**+0.0037 full / +0.0043 proxy**), std also shrinks.
  per-seed full: +0.0046/+0.0046/+0.0028/+0.0038/+0.0029.

Discrete-hazard on the same bio set adds nothing (redundant). CONFIRMS the leader's edge is
FEATURE-SET diversity, not model-family diversity. Adopt as v7 member.

## §24 · Round 18 submission — v7 = 0.70 public LB (22 Dec)

`novartis-notebook-v7` (kernel v1, ref **60266108**): 7-member blend (+ bio CatBoost-AFT). Kaggle
OOF 0.6466 (v6 0.6453). Public LB **0.70** — unchanged from v6. The bio member is a real CV gain
(+0.0037/+0.0043, 5/5 seeds positive, lower variance) but the 2-decimal public split does not move.
v7 is the stronger model to keep (better OOF + stability) even though the public score is flat.

## §25 · Round 19 — pairwise-logit ranker on bio set ADOPTED (20 Dec)

Leader #1's PairLogit (direct C-index surrogate, median-impute + missing flags + clip + z-score) on
the bio feature set: standalone 0.6403 (vs round-8 pair 0.618 — proper preprocessing matters).
5-seed paired deltas vs v7: **+0.0016 full / +0.0006 proxy**, all seeds positive
(+0.0021/+0.0015/+0.0012/+0.0018/+0.0013 full). Consistent small win, no proxy degradation -> adopt
as v8 member.

## §26 · Round 19 submission — v8 = 0.70 public LB (22 Dec)

`novartis-notebook-v8` (kernel v1, ref **60267613**): 8-member blend (+pair-logit). Kaggle OOF 0.6475
(v7 0.6466). Public LB **0.70** — flat. Three leader #1 techniques adopted (panel, bio, pair) with
cumulative CV +0.0053 full / +0.0049 proxy over the tuned 5-model baseline, but the 2-decimal public
split is pinned at 0.70. Conclusion: the leader's 0.72 is the trial-side (SurvPFN + per-study
clinical models) + ensemble breadth, not reachable from observable-data CV.

## §27 · Round 20 — three ports from the #1 evaluator, done honestly (22 Dec)

1. **Spearman redundancy (8 members):** mean off-diagonal |rho|=0.678. The 5 tuned design members
   are 0.69-0.94 mutually correlated; **panel is the lone decorrelated member** (0.19-0.42 vs all);
   bio/pair sit mid-band (0.70-0.84). Confirms the ensemble is heavily redundant -> why marginal
   gains are small.
2. **Nested shrunk Dirichlet weights (honest: fit outer-train, score outer-val):** FULL equal 0.6295
   -> nested-shrunk 0.6298 (**+0.0003**); TRIAL-PROXY 0.6169 -> 0.6174 (**+0.0005**). Weight
   optimisation is a DEAD END out-of-sample. The selected weights DO concentrate on bio/panel (bio
   0.23/0.29, panel 0.20/0.15, xgb_aft/rsf ~0.04) but that preference does not generalise — the
   reviewer's in-sample weight C was pure selection bias.
3. **Broader shift-stress (seed 42):** 8-member rank blend clean 0.6477 -> shifted 0.6450
   (**-0.0026**). Per member: coxnet -0.0057, bio -0.0057 (recording totals still protocol-sensitive),
   cat_aft -0.0042, xgb -0.002, rsf -0.0009, pair -0.0002, panel 0.0000 (invariant by construction).
   Blend robust; diversity (esp. panel) absorbs the shift.

CONCLUSION: the registry-side model is saturated — no honest lever remains on the observable data.

## §28 · Round 21 — leader's Compact_IPCW_P head ADOPTED as v9 member (22 Dec)

Ported the leader #1's single strongest component — Compact_IPCW_P (IPCW CatBoost horizon
classifiers 7 horizons x 3 seeds on CLIN + CLIN_MEAS, plus a PairLogit on CLIN; ~50-feature compact
clinical set, T-99 horizons). Tested honestly on OUR 5-seed folds:

  standalone 0.6565/0.6455 (beats every v8 member; best v8 member = pair 0.6403).
  v8 0.6435/0.6311 -> v9 0.6470/0.6350 (**+0.0035 full / +0.0039 proxy**, all 5 seeds positive).

This REFINES the earlier "registry saturated" conclusion: our v8 was ~0.0035-0.004 below the leader's
registry side, via this compact-clinical IPCW+pair head (a feature+objective axis we did not have).
Adopt as v9.

## §29 · Round 21 submission — v9 = 0.70 public LB (22 Dec)

`novartis-notebook-v9` (kernel v1, ref **60292864**): 9-member blend (+leader Compact_IPCW_P).
Kaggle OOF 0.6500 (v8 0.6466). Public LB **0.70** — flat for the 4th time.

The compact head is a real member (+0.0035/+0.0039, 5/5 seeds, standalone 0.6565 — the strongest
single member we've ever had), and v9 is our best model (CV 0.6470/0.6350, +0.0088 over v6). Yet the
2-decimal public LB does not move. Definitive: the metric is 50% STUDYTYPE=1 (unmeasurable from
train), so even a +0.0088 registry-side CV gain is diluted below the rounding threshold on the
public split. The 0.70 -> 0.72 gap is the trial side, full stop.
