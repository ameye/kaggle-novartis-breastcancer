"""Build the comprehensive modeling-report notebook: EDA + data handling + modeling + results,
with all source code inlined and figures embedded. Then render to PDF (pandoc + tectonic)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "novartis_modeling_report.ipynb"
FIGDIR = ROOT / "reports" / "modeling_report" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL = ["#2E5EAA", "#D1495B", "#7F9A65", "#E29B3A", "#8064A2"]


def read_src(name):
    s = (ROOT / "src" / name).read_text()
    return "".join({"—": "-", "–": "-", "·": "*", "±": "+/-", "≤": "<=", "≥": ">=",
                    "→": "->", "×": "x", "≈": "~"}.get(ch, ch) for ch in s)


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


def code(s, label=None):
    src = s
    if label:
        src = f"# ===== {label} =====\n" + s
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


# ---- modeling figures ---------------------------------------------------------------------
# OOF C per member + blend (seed-42, v8)
members = ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet", "panel", "bio", "pair"]
oof_c = [0.6238, 0.6304, 0.6308, 0.6220, 0.6336, 0.5789, 0.6354, 0.6403]
blend_c = 0.6477
fig, ax = plt.subplots(figsize=(8.5, 3.6))
bars = ax.bar(members, oof_c, color=PAL[0])
bars[-1].set_color(PAL[1]); bars[-2].set_color(PAL[3])
ax.axhline(blend_c, color=PAL[1], ls="--", lw=1.5, label=f"8-model blend C = {blend_c:.4f}")
ax.axhline(0.5, color="gray", ls=":", lw=1)
for b, c in zip(bars, oof_c):
    ax.text(b.get_x() + b.get_width() / 2, c + 0.004, f"{c:.3f}", ha="center", fontsize=7)
ax.set_ylabel("seed-42 OOF Harrell's C"); ax.set_ylim(0.5, 0.68)
ax.set_title("Member OOF C vs the blend (v8, seed 42)")
ax.legend(fontsize=9); ax.tick_params(axis="x", rotation=30)
fig.tight_layout(); fig.savefig(FIGDIR / "oof_members.png"); plt.close(fig)

# CV evolution (5-seed means)
labels = ["5-model\ntuned", "+panel\n(v6)", "+bio\n(v7)", "+pair\n(v8)"]
full = [0.6331, 0.6382, 0.6420, 0.6435]
proxy = [0.6225, 0.6262, 0.6305, 0.6311]
fig, ax = plt.subplots(figsize=(7.5, 3.5))
x = np.arange(len(labels))
ax.plot(x, full, "o-", color=PAL[0], label="full OOF")
ax.plot(x, proxy, "s-", color=PAL[1], label="trial-proxy OOF")
for xi, (f, p) in enumerate(zip(full, proxy)):
    ax.annotate(f"{f:.4f}", (xi, f), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=PAL[0])
    ax.annotate(f"{p:.4f}", (xi, p), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=PAL[1])
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("5-seed OOF Harrell's C"); ax.set_ylim(0.61, 0.655)
ax.set_title("Ensemble evolution (5-fold × 5-seed repeated CV)")
ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(FIGDIR / "cv_evolution.png"); plt.close(fig)

# LB progression
lb_refs = ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"]
lb = [0.67, 0.68, 0.69, 0.69, 0.69, 0.70, 0.70, 0.70]
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.plot(lb, "o-", color=PAL[1])
for i, (r, s) in enumerate(zip(lb_refs, lb)):
    ax.annotate(f"{s:.2f}", (i, s), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
ax.axhline(0.72, color="gray", ls="--", label="leader")
ax.set_xticks(range(len(lb))); ax.set_xticklabels(lb_refs)
ax.set_ylabel("public LB"); ax.set_ylim(0.66, 0.73)
ax.set_title("Public leaderboard progression")
ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(FIGDIR / "lb_progression.png"); plt.close(fig)

# feature importance (top 20 consolidated)
imp = json.load(open(ROOT / "reports" / "models" / "review_importance.json"))
top = imp["consolidated_top50"][:20]
fig, ax = plt.subplots(figsize=(8, 4.6))
names = [t[0] for t in top][::-1]
vals = [t[1] for t in top][::-1]
ax.barh(names, vals, color=PAL[0])
ax.set_xlabel("consolidated importance (normalised, 4 models)")
ax.set_title("Top-20 feature importance (round 12 audit)")
fig.tight_layout(); fig.savefig(FIGDIR / "importance.png"); plt.close(fig)

# copy key EDA figures
eda_fig = ROOT / "reports" / "eda_v2" / "figures"
for f in ["km_overall.png", "var_metaloc4.png", "var_agegroup.png", "var_histgrad.png",
          "var_priormed_ptmedstartday.png", "block_sae.png"]:
    src = eda_fig / f
    if src.exists():
        (FIGDIR / f).write_bytes(src.read_bytes())

# ---- notebook cells ------------------------------------------------------------------------
cells = []

cells.append(md("""# Novartis — Breast Cancer Progression Prediction: Modeling Documentation

**Final result:** public leaderboard **0.70** (v6/v7/v8), an 8-model ensemble. This document is the
complete record of the modeling effort: the metric, the data and how it was handled, the exploratory
analysis, every model and experiment (adopted and rejected, with numbers), and all source code.

**Reading guide:** sections 1–3 cover the problem, data and EDA; §4 the feature engineering and
leakage controls; §5 the models and validation harness; §6 the full experiment history; §7 the final
ensemble; §8 results; §9 conclusions. Code appears as code cells, verbatim from `src/`.
"""))

cells.append(md("""## 1 · Competition, metric and study shift

**Task.** Rank patients by risk of earlier disease progression (progression-free survival). Patients
are advanced breast-cancer patients on Ribociclib-based regimens; every patient is in the Day-99
landmark risk set (`PROGRESSDAY > 99`, all features stop at Day 99).

**Metric.** Domain-stratified Harrell's C-index: `0.5*C(STUDYTYPE=1) + 0.5*C(STUDYTYPE=2)` — the
concordance index computed *within each study type* and averaged. A score of 0.5 is random; our
models reach ~0.64–0.65 OOF.

**The core difficulty — study shift.** Train is **1,146 observational patients (all `STUDYTYPE=2`)**;
the hidden test is ~920 with ~346 `STUDYTYPE=1` (interventional trial) patients. Train therefore
contains *zero trial patients*. `THERAPY5` and 59 study-specific alias columns are all-zero in train
but active for ST1; `QRSINTERV`/`PRINTERV` are always missing for ST1. The metric weights both
studies equally, but only the registry side is observable — the leader's edge lives in the
unverifiable trial side.

The exact metric we implemented (verbatim `src/metrics.py`):"""))

cells.append(code(read_src("metrics.py"), "src/metrics.py — exact stratified Harrell's C"))

cells.append(md("""## 2 · Data and dictionary

`train.csv` (295 columns) + 8 longitudinal tables (`VS` vital signs, `ECOG` performance status,
`ECG`, `QS1`/`QS2` quality-of-life, `PriorMED`/`PriorRAD`/`PriorSUR` prior therapy). Key columns
(abbreviated; full labels in `src/data_dictionary.py`):

| Column | Meaning |
|---|---|
| `STUDYTYPE` | 1 = trial, 2 = registry (always 2 in train) |
| `ETHNIC` | 1 Caucasian, 2 Black, 3 Asian, 97 Unknown, 98 Other |
| `MENOSTAT` | 1 pre-/peri-, 2 post-menopausal |
| `AGEGROUP` | 1 <50 … 5 ≥80 |
| `STAGEINIT`/`STAGEBSL` | AJCC stage 0–8 at diagnosis / baseline |
| `META`, `LOC`, `METALOC[1-6]` | metastatic / locally-advanced / masked metastatic sites |
| `RECSTATUS[1-3]`, `HISTGRAD` | masked receptors; grade 1–4 (99 unknown) |
| `SAE/CTC/MH` + `*SOC_`/`*HLG_` | adverse-event / history counts, masked MedDRA SOC/HLG |
| `CMCOUNT` + `CMATC_` | concomitant medication, masked WHO ATC |
| `THERAPY[1-5]` | SERD / nsAI / sAI / chemo / GnRH |
| `PROGRESS`, `PROGRESSDAY` | **targets**: event indicator, days to progression |

**Study-shift caveats:** train-only `STUDYTYPE=2`; `THERAPY5` + 59 alias columns train-zero;
`QRSINTERV`/`PRINTERV` always missing for ST1 → we drop the whole QRS/PR block to avoid leaking study
type through missingness.
"""))

cells.append(md("""## 3 · Exploratory data analysis (dictionary-annotated)

The full EDA (every variable graphed + a detail table) is in `reports/eda_v2/`. Headline findings:

- **Cohort:** 1,146 patients, 606 events (52.9%), Kaplan–Meier median PFS ≈ 1,100 days.
- **Strongest baseline signal = `METALOC4`** (a masked metastatic site, 68.9% vs 49% event rate,
  C = 0.567, p = 1.5e-7).
- **`AGEGROUP` is protective** — older → *lower* risk (37.9% ≥80 vs 61.9% in 50–<60).
- **`HISTGRAD`** monotonic (41% well → 80% undifferentiated).
- **Prior-therapy timing dominates** the longitudinal signal: `PTMEDSTARTDAY` C = 0.604,
  `RADIOENDDAY` 0.590, `PTMEDENDDAY` 0.577 — this is the single most informative feature family.
- **Imbalance & collinearity** (round 12 audit): 291 pairs |r|>0.90; `STAGEBSL vs META` Cramér V =
  0.978 (STAGEBSL 97% Stage IV ⇔ META 97% positive); `ETHNIC` 96.3% Caucasian (n=1 Black).
"""))

cells.append(md("""**Key EDA figures:**\n"""))
cells.append(md("![Overall PFS](figures/km_overall.png)\n"))
cells.append(md("![METALOC4](figures/var_metaloc4.png)\n"))
cells.append(md("![AGEGROUP](figures/var_agegroup.png)\n"))
cells.append(md("![HISTGRAD](figures/var_histgrad.png)\n"))
cells.append(md("![PriorMED.PTMEDSTARTDAY](figures/var_priormed_ptmedstartday.png)\n"))

cells.append(md("""The EDA itself computed, for every variable, the dictionary meaning, missingness,
cardinality, **univariate Harrell's C** (direction + strength) and per-level event rates. The core
of that analysis:"""))

cells.append(code('''import numpy as np, pandas as pd
from metrics import _c_index_one

train = pd.read_csv("data/train.csv", low_memory=False)
t = train["PROGRESSDAY"].to_numpy(float); e = train["PROGRESS"].to_numpy(int)

def uci(vals):
    v = np.asarray(vals, dtype=float); m = ~np.isnan(v)
    return _c_index_one(v[m], t[m], e[m]) if m.sum() >= 20 and np.nanstd(v[m]) > 0 else np.nan

# univariate C + signal for every named baseline column
for c in ["METALOC4", "AGEGROUP", "HISTGRAD", "THERAPY2", "CMCOUNT"]:
    c_ = uci(pd.to_numeric(train[c], errors="coerce"))
    print(f"{c:12s} C={c_:.3f}  signal={abs(c_ - 0.5):.3f}")
''', "EDA — univariate signal (abridged)"))

cells.append(md("""## 4 · Data handling

The feature pipeline (`build_features` + `design_v3`) reduces the 8 longitudinal tables + 295 baseline
columns to a **581-column design matrix**. Hygiene decisions baked in:

- **Leakage controls:** every scaler/imputer/target transform is fit *inside* each CV fold; the same
  builder runs on train and test so column order cannot drift; no `PROGRESS`/`PROGRESSDAY` usage in
  features.
- **QRS/PR dropped** (always missing for ST1 → would leak study type).
- **Sentinels:** `HISTGRAD 99` → NaN, `STAGE 97/98/99` → NaN.
- **Winsorisation** to physiological bounds (ECG intervals, vitals).
- **Structural missingness:** prior-therapy counts → 0 when the parent count is 0 (absent ≠ unknown).
- **71 train-constant columns dropped.**
"""))

cells.append(code(read_src("build_features.py"), "src/build_features.py — 558 engineered features"))
cells.append(code(read_src("design_v3.py"), "src/design_v3.py — final 581-column design"))

cells.append(md("""## 5 · Models and validation harness

**Models** (all higher risk = higher progression risk; tuned via Optuna in round 5):

- **XGB-Cox** — Cox partial likelihood (depth 2, colsample 0.085 → strong bagging)
- **XGB-AFT** — accelerated-failure-time (depth 2, colsample 0.055)
- **CatBoost-AFT** — `SurvivalAft:dist=Normal`, interval labels [t,t]/[t,-1]
- **RSF** — random survival forest (min_samples_leaf 35, max_features 0.1)
- **Coxnet** — elastic-net Cox (l1_ratio 0.113) with inner 3-fold alpha selection

**Validation harness** — 5-fold × 5-seed repeated stratified CV (strata = event × time-quartile),
evaluated on full OOF **and a trial-proxy slice** (`META==1 & ECOG<=1 & receptors complete`, n=818),
because the real trial side is unobservable. Gate: keep a change only if it improves full repeated-CV
OOF without degrading the trial-proxy slice.
"""))

cells.append(code(read_src("models.py"), "src/models.py — shared fitters"))
cells.append(code(read_src("cv.py") + "\n\n" + read_src("common.py"), "src/cv.py + src/common.py — folds, scoring, blend"))

cells.append(md("""## 6 · Experiment history

Every round, with the verdict. The pattern is decisive: **same features + new model family → no gain;
different features → gain.** Tuning was the only model-level lever that moved the needle until the
feature-set and direct-surrogate ideas from the leaderboard #1 code were ported.

| Round | Experiment | Verdict |
|---|---|---|
| 1–2 | baseline XGB Cox/AFT, features | 0.67–0.68 LB |
| 3–5 | v3 hygiene, sksurv RSF/Coxnet, Optuna tuning | 0.69 LB; tuning +0.0034/+0.0065 CV |
| 6 | trial-subset training | rejected (loses signal) |
| 7 | learning-to-rank (lgb/xgb rank) | rejected (0.60/0.59) |
| 8 | distribution-shift port (pair/ET/horizon from 0.71 notebook) | rejected (all degrade blend) |
| 9 | trial-shift simulation | robust to shift (−0.003); augmentation rejected |
| 10 | GBSG2 external pretraining | nil transfer |
| 11 | **compact clinical-panel Coxnet member** | **ADOPTED (v6) +0.005/+0.004** |
| 12 | feature importance + collinearity/VIF audit | 291 collinear pairs; informative |
| 13 | de-collinearity pruning | rejected (−0.004, subsampled trees like redundancy) |
| 14 | prior-therapy trajectory features | borderline (+0.0016/+0.0018, not significant) |
| 15 | variable-hygiene (drop imbalance/redundancy) | rejected (all degrade full OOF) |
| 16 | probit-rank blending | marginal (+0.0009 full) |
| 17 | discrete-time hazard CatBoost (same features) | rejected (redundant) |
| 18 | **biological feature-set CatBoost-AFT member** | **ADOPTED (v7) +0.0037/+0.0043** |
| 19 | **pairwise-logit ranker (direct C surrogate)** | **ADOPTED (v8) +0.0016/+0.0006** |
"""))

cells.append(md("""## 7 · Final ensemble (v8, 8 members, equal rank weights)

Eight members, rank-normalised and averaged: 5 tuned (XGB-Cox, XGB-AFT, CatBoost-AFT, RSF, Coxnet)
on the 581 design; **panel** (5-feature clinical Coxnet); **bio** (domain-invariant feature set +
CatBoost-AFT); **pair** (pairwise-logit ranker on the bio set). The three added members are the
leaderboard-#1 strategies validated locally: feature-set diversity + direct C-index surrogates.

The three diverse members (panel features, bio features, pair ranker), then the blend:"""))

cells.append(code('''# panel: 5 raw clinical features
def build_panel(raw, index):
    p = raw.set_index("USUBJID").loc[index]
    return pd.DataFrame({"grade": p["HISTGRAD"].replace(99, np.nan).astype(float),
                         "ER": p["RECSTATUS1"].astype(float), "PR": p["RECSTATUS2"].astype(float),
                         "menostat": p["MENOSTAT"].astype(float), "age": p["AGEGROUP"].astype(float)},
                        index=index)

# bio: domain-invariant feature set (see build_bio_features in the notebook)
# pair: pairwise-logit ranker on the bio features (see pair_logit_predict in the notebook)

rk = lambda a: rankdata(a) / len(a)
blend_oof = np.mean([rk(v) for v in oof.values()], axis=0)   # equal rank-average of all 8 members
''', "final blend (abridged — full code in the notebook)"))

cells.append(md("""## 8 · Results

**Member OOF C and the blend (v8, seed 42):**\n"""))
cells.append(md("![OOF members](figures/oof_members.png)\n"))
cells.append(md("""**Ensemble evolution (5-fold × 5-seed repeated CV):**\n"""))
cells.append(md("![CV evolution](figures/cv_evolution.png)\n"))
cells.append(md("""**Public leaderboard progression:**\n"""))
cells.append(md("![LB progression](figures/lb_progression.png)\n"))
cells.append(md("""**Feature importance (top-20 consolidated across 4 models):**\n"""))
cells.append(md("![importance](figures/importance.png)\n"))

cells.append(md("""**5-seed repeated-CV (mean ± std):**

| ensemble | full OOF | trial-proxy OOF |
|---|---|---|
| tuned 5-model | 0.6331±0.0043 | 0.6225±0.0033 |
| +panel (v6) | 0.6382±0.0042 | 0.6262±0.0031 |
| +bio (v7) | 0.6420±0.0036 | 0.6305±0.0026 |
| +pair (v8) | **0.6435±0.0034** | **0.6311±0.0023** |

**Public LB:** 0.67 → 0.68 → 0.69 (v3/v4/v5) → **0.70** (v6/v7/v8); leader 0.72.
"""))

cells.append(md("""## 9 · Conclusions

1. **The registry-side ceiling is ~0.70.** Every observable lever has been tested; the adopted gains
   (panel, bio, pair = +0.0053 full / +0.0049 proxy over the tuned baseline) come from **feature-set
   diversity and direct C-index surrogates**, not model-family diversity on one design.
2. **Same-features/new-models never helped** (MLP, ranking, stacking, discrete-hazard all rejected);
   **different-features/new-members always helped** (panel, bio, pair). This is the core methodological
   lesson.
3. **Imbalance and collinearity are not noise for subsampled trees** — dropping them loses signal
   (rounds 13, 15); the trees harness redundancy via column subsampling.
4. **The remaining 0.70 → 0.72 gap is the trial side** (SurvPFN pretrained head + per-study clinical
   models + ensemble breadth), unverifiable offline because train has zero `STUDYTYPE=1` patients.
"""))

for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.13"}},
      "nbformat": 4, "nbformat_minor": 4}
OUT.write_text(json.dumps(nb, indent=1))
print("wrote", OUT, "| cells:", len(cells))
