"""Model report: CV comparison chart + MODEL_REPORT.md."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "models"
res = pd.read_csv(OUT / "cv_results.csv")

fig, ax = plt.subplots(figsize=(9, 4.6))
r = res.iloc[::-1].reset_index(drop=True)
y = range(len(r))
colors = ["#2E5EAA" if m in ("single_prior",) else ("#D1495B" if "blend" in m else "#7F9A65") for m in r.model]
ax.barh(list(y), r.cv_c_index, color=colors, height=0.62)
ax.errorbar(r.cv_c_index, list(y), xerr=r.fold_sd, fmt="none", ecolor="#333", elinewidth=1, capsize=3)
for i, v in enumerate(r.cv_c_index):
    ax.text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=9)
ax.set_yticks(list(y)); ax.set_yticklabels(r.model, fontsize=9)
ax.axvline(0.5, color="black", lw=0.8, ls="--")
ax.set_xlim(0.50, 0.66)
ax.set_xlabel("Pooled out-of-fold Harrell's C-index (5-fold)")
ax.set_title("Novartis breast cancer — survival model CV comparison (mean ± fold SD)")
fig.tight_layout()
fig.savefig(OUT / "cv_comparison.png", dpi=150)
plt.close(fig)

md = f"""# Modelling report — round 1

## CV results (train, STUDYTYPE = 2, n = 1,146, 606 events)

5-fold stratified on (event × follow-up-time quartile), fixed seed 42. Pooled out-of-fold
Harrell's C-index (the competition metric within the single training stratum). Fold SD across
the 5 folds in brackets.

{res.to_markdown(index=False)}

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
"""
(OUT / "MODEL_REPORT.md").write_text(md)
print("wrote", OUT / "MODEL_REPORT.md", "and cv_comparison.png")
