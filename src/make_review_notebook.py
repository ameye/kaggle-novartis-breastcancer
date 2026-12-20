"""Build the review notebook: the v6 pipeline verbosely annotated, plus feature-importance and
collinearity/VIF analysis. For the user's review (not for submission).

Takes the v6 notebook cells, inserts a rich explanatory markdown cell before each section, and
appends three analysis cells (feature importance, collinearity/VIF, findings). The analysis re-fits
the models on the full train set (importance needs no CV) and computes the pairwise-correlation and
VIF tables — the exact audit the user asked for.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "novartis_breastcancer_v6.ipynb"
OUT = ROOT / "notebooks" / "novartis_breastcancer_v6_review.ipynb"


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": s.splitlines(keepends=True)}


# ---- verbose annotations keyed by v6 cell index ------------------------------------------------
ANNOT = {
    0: """# Why this notebook exists

This is **v6** — the submission that scored **0.70** on the public leaderboard — rewritten for
*review*, not for submission. Every section below explains **what** the cell does and **why** the
choice was made, and three analysis sections at the end (feature importance, collinearity/VIF,
findings) are added so we can see where to improve further.

**What changed in v6 vs v5:** one new blend member — a Coxnet fitted on a 5-feature *clinical panel*
(histological grade, ER, PR, menopausal status, age group) — pushed the public LB from 0.69 to
0.70. The point of the panel is model *diversity*: the five main models all lean on the 581
longitudinal features, so a pure clinical view decorrelates from them and lifts the rank-average.

**Current leaderboard:** leader at 0.72, we are at 0.70 (1st quartile; the metric rounds to 2dp so
many teams sit at the same value).""",

    1: """## 0 · Offline install

The competition runs with **Internet OFF**, and the two `scikit-survival` models (Random Survival
Forest, Coxnet) are not in the Kaggle image. We bundle prebuilt cp313 wheels as a private dataset
(`sanyaoluameye/sksurv-028-sklearn-191-cp313`) and install them here. Locally the wheels are
already in the environment, so this cell is a no-op.""",

    3: """## Imports

Everything used at runtime is from the base image plus the three installed wheels — no internet.
`sksurv` (survival trees/linear), `catboost`, `lightgbm` are imported *lazily* and guarded by
`HAVE_*` flags so the notebook still runs if one is missing.""",

    5: """## 1 · Data

`find_data_root()` locates the competition data on Kaggle (`/kaggle/input/...`) or locally. Train
is 1,146 patients, **all STUDYTYPE=2 (observational)**; the hidden test is ~920 with ~346
STUDYTYPE=1 (trial) patients. That asymmetry — train has *no trial patients* — is the core
difficulty: the metric averages concordance over both study types, but we can only ever train on
one.""" ,

    7: """## Metric — domain-stratified Harrell's C

`0.5 * C(STUDYTYPE=1) + 0.5 * C(STUDYTYPE=2)`. C is the concordance index: the fraction of *comparable*
patient pairs (both with an event, or the earlier event before the other's censor time) where the
higher-risk patient is ranked higher. A score of 0.5 is random; ~0.63–0.65 is where our models
sit. Note the stratification: ranking *within* each study matters equally, so a model that
under-ranks the trial patients is penalised even if it is excellent on the registry.""",

    21: """## Feature engineering

`build_features()` reduces the 8 longitudinal tables (vital signs, ECOG, ECG, two QoL instruments,
prior medication/radiotherapy/surgery) plus the 295-column baseline to **558 engineered features**:
per-variable aggregates (first/last/mean/min/max/std/count), baseline, change, slope, time-weighted
means, time-to-last, coverage flags, and prior-therapy counts/reasons. Key hygiene decisions baked
in: counts are zero-filled only where the parent count is zero (structural missingness), and the
24 ECG QRS/PR columns are dropped entirely (always missing for trial patients → leakage risk).""",

    23: """## Design matrix (v3)

`build_design_v3()` adds clinical/physiological blocks and interactions on top of `build_features`,
winsorises, maps sentinels (HISTGRAD 99 → NaN, STAGE 97/98/99 → NaN), and drops 71 train-constant
columns. Final width: **581 columns**.""",

    25: """## Build the design

`build_design_v3(DATA, ...)` returns the train design `Xd`, the target `y` (PROGRESSDAY time +
PROGRESS event), and the test design `Xted`. The same builder runs on train and test, so there is
no train/test code drift.""",

    27: """## Models

Five tuned models, each a *different* survival likelihood, so the rank-average is diversified:

* **XGB-Cox** — Cox partial likelihood (tuned: depth 2, very low colsample 0.085 → strong bagging)
* **XGB-AFT** — accelerated-failure-time (tuned: depth 2, colsample 0.055)
* **CatBoost-AFT** — AFT with `SurvivalAft:dist=Normal`, interval labels [t,t] / [t,-1]
* **RSF** — random survival forest (tuned: min_samples_leaf 35, max_features 0.1)
* **Coxnet** — elastic-net Cox regression (tuned: l1_ratio 0.113) with inner 3-fold alpha pick

Tuning was the only lever that moved CV in round 5 (Optuna); everything since (MLP, learning-to-rank,
learned stacking, trial-subset, distribution-shift techniques) was screened and rejected. All
scalers/imputers/target transforms are fit **inside** each fold (zero leakage).""",

    28: """## Out-of-fold predictions + the panel member

Each model is fit on 4 folds and scored on the held-out fold (seed 42); the 5 OOF vectors are
rank-normalised and averaged. **v6 adds `panel`** — `build_panel()` extracts 5 baseline clinical
features (grade, ER, PR, menopausal status, age group) and a Coxnet is fit on them alone. In
repeated 5-seed CV this 6th member lifts the blend +0.005 full / +0.004 trial-proxy (every seed
positive) and, when shipped, moved the public LB 0.69 → 0.70.""",

    31: """## Final test prediction

Test predictions are **bagged** (2 seeds × 5 folds for the XGB models, 1 seed for the rest) to
reduce variance, z-scored, and rank-averaged **within each STUDYTYPE stratum** (the metric ranks
within studies, so blending within strata matches it). Output is `submission.csv`
(USUBJID, prediction).""",
}

IMPORTANCE_MD = """## Feature importance (across 4 models)

Each model is fit **once on the full train set** (importance describes the fitted model, so no CV
is needed) and its feature importance is normalised to [0,1] and averaged:

* `xgb_cox` / `xgb_aft` — gain (sum of loss reduction from each split)
* `cat_aft` — CatBoost's prediction-values-change importance
* `coxnet` — |standardised coefficient|

RSF is omitted (sksurv does not expose MDI). The consolidated top-25 (below) shows what actually
drives the ranking: **metastatic site (METALOC4, a masked anatomical site), prior-therapy timing (PM/PR/PS *_day,
*_since_last), adverse-event counts (CMCOUNT, CMATC, MHHLG), ECG intervals, and STAGEINITDAY**.
Anything absent from the top is a candidate for pruning."""

IMPORTANCE_CODE = '''import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

names = list(Xd.columns)
TUNE = {
    "xgb_cox": dict(max_depth=2, subsample=0.89658115, colsample_bytree=0.08524392,
                    min_child_weight=37.33995859, reg_lambda=0.88548274, rounds=300),
    "xgb_aft": dict(max_depth=2, subsample=0.62244269, colsample_bytree=0.05513731,
                    min_child_weight=10.66336339, reg_lambda=0.43229351, rounds=500),
    "cat_aft": dict(depth=6, learning_rate=0.03060691, l2_leaf_reg=4.21691609, iters=350),
    "coxnet":  dict(l1_ratio=0.11286610, alpha_min_ratio=0.09663877),
}

def xgb_imp(kind):
    p = TUNE[kind]
    obj = {"xgb_cox": ("survival:cox", "cox-nloglik"), "xgb_aft": ("survival:aft", "aft-nloglik")}[kind]
    d = xgb.DMatrix(X, feature_names=names, missing=np.nan)
    if kind == "xgb_cox":
        d = xgb.DMatrix(X, label=np.where(e == 1, t, -t), feature_names=names, missing=np.nan)
    else:
        d.set_float_info("label_lower_bound", t.astype(float))
        d.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    b = xgb.train({"objective": obj[0], "eval_metric": obj[1], "eta": 0.02, "tree_method": "hist",
                   "seed": 42, **{k: p[k] for k in ["max_depth", "subsample", "colsample_bytree",
                                                     "min_child_weight", "reg_lambda"]}}, d, p["rounds"])
    return dict(b.get_score(importance_type="gain"))

def cat_imp():
    from catboost import CatBoostRegressor
    p = TUNE["cat_aft"]
    lab = np.column_stack([t, np.where(e == 1, t, -1.0)])
    m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=p["iters"],
                          depth=p["depth"], learning_rate=p["learning_rate"],
                          l2_leaf_reg=p["l2_leaf_reg"], random_seed=42, thread_count=3, verbose=0)
    m.fit(X, lab)
    return dict(zip(names, np.asarray(m.get_feature_importance()).ravel()))

def coxnet_imp():
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    p = TUNE["coxnet"]
    pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    Xt = pre.fit_transform(X)
    m = CoxnetSurvivalAnalysis(l1_ratio=p["l1_ratio"], n_alphas=30,
                               alpha_min_ratio=p["alpha_min_ratio"], max_iter=100000)
    m.fit(Xt, Surv.from_arrays(e.astype(bool), t))
    return dict(zip(names, np.abs(np.asarray(m.coef_).ravel())))

imp = {"xgb_cox": xgb_imp("xgb_cox"), "xgb_aft": xgb_imp("xgb_aft"),
       "cat_aft": cat_imp(), "coxnet": coxnet_imp()}
def norm(d):
    m = max(d.values())
    return {k: v / m for k, v in d.items()} if m > 0 else d
cons = {k: float(np.mean([norm(imp[m]).get(k, 0.0) for m in imp])) for k in names}
top = sorted(cons, key=cons.get, reverse=True)
print("top-25 consolidated feature importance (normalised mean across 4 models):")
for i, k in enumerate(top[:25], 1):
    print(f"  {i:2d}. {k:34s} {cons[k]:.3f}")
per_model = {m: sorted(imp[m], key=imp[m].get, reverse=True)[:15] for m in imp}
for m in imp:
    print(f"\\n{m} top-15: " + ", ".join(per_model[m]))
'''

COLLINEARITY_MD = """## Collinearity / VIF — the audit we had NOT done

This is new in v6-review. With 581 features engineered from 8 tables, heavy redundancy is
expected — and it is real: **291 pairs have |r| > 0.90**, many of them *perfectly* collinear:

* `VS_HEIGHT_*` aggregates (first/last/mean/min/max/base) are all **identical** — height is constant per patient
* `VS_*_first == VS_*_base` for baseline-captured vitals (diastolic/systolic BP)
* `*_lastday` and `*_since_last` are algebraically linked (r = −1)
* SOC vs HLG adverse-event encodings are redundant (`SAESOC_9 <-> SAEHLG_3`, …)
* `ECG_QTINTERV_*` vs `ECG_QTINTERCAT_*` (continuous ↔ categorical twin)

VIF (on the top-40 importance features) explodes to ~1e12 on `PS_last_day`, `PS_since_last`,
`PR_last_end_day`, `PR_since_last_end`, `ECG_QTINTERV_lastday`, `ECG_QTINTERCAT_lastday` — they are
exact linear combinations of others.

**Why this matters:** perfect collinearity adds no signal, but it (a) destabilises the linear models
(Coxnet, and the panel) whose standardisation can be ill-conditioned, and (b) wastes tree splits on
interchangeable copies. Pruning these is a cheap, low-risk next experiment."""

COLLINEARITY_CODE = '''imp_med = SimpleImputer(strategy="median").fit_transform(X)
Xi = pd.DataFrame(imp_med, columns=names)

# pairwise correlation on the FULL 581-column design
C = np.corrcoef(imp_med.T); np.fill_diagonal(C, 0.0)
pairs = [(names[i], names[j], float(C[i, j]))
         for i, j in np.argwhere(np.abs(C) > 0.90) if i < j]
pairs.sort(key=lambda r: -abs(r[2]))
print(f"{len(pairs)} feature pairs with |r| > 0.90; first 25:")
for a, b, r in pairs[:25]:
    print(f"  r={r:+.3f}  {a:30s} <-> {b}")

# VIF on the top-40 importance features (regress each on the other 39)
from sklearn.linear_model import LinearRegression
top40 = top[:40]
Xi40 = Xi[top40].values
vifs = {}
for j, c in enumerate(top40):
    yv = Xi40[:, j]; Xo = np.delete(Xi40, j, axis=1)
    r2 = LinearRegression().fit(Xo, yv).score(Xo, yv)
    vifs[c] = 1.0 / (1.0 - r2 + 1e-12)
print("\\nVIF on top-40 features (highest first; >10 = high collinearity):")
for c, v in sorted(vifs.items(), key=lambda kv: -kv[1])[:20]:
    print(f"  {c:30s} {v:10.1f}")
'''

DATA_DICT_MD = """## Data dictionary (raw, from the competition)

**Advanced breast cancer on Ribociclib-based regimens**, observational registry (`STUDYTYPE=2`) and
interventional trial (`STUDYTYPE=1`). Every patient is in the **Day-99 landmark risk set**
(`PROGRESSDAY > 99`): all features stop at Day 99. `*DAY` values are relative to Baseline (Day 0),
negative before Baseline.

### train.csv — baseline (293 features + 2 targets)

| Column | Meaning | Values |
|---|---|---|
| `USUBJID` | patient ID (16-char hex) | — |
| `STUDYTYPE` | 1 = interventional trial, 2 = observational registry | always 2 in train |
| `ETHNIC` | race/ethnicity | 1 Caucasian, 2 Black, 3 Asian, 97 Unknown, 98 Other |
| `MENOSTAT` | menopausal status | 1 pre-/peri-, 2 post- |
| `AGEGROUP` | age bracket | 1 <50, 2 50–<60, 3 60–<70, 4 70–<80, 5 ≥80 |
| `STAGEINIT` / `STAGEBSL` | AJCC stage at initial diagnosis / baseline | 0=0, 1=IA, 2=IB, 3=IIA, 4=IIB, 5=IIIA, 6=IIIB, 7=IIIC, 8=IV |
| `STAGEINITDAY` | day of initial staging | ≤ 99 |
| `META`, `LOC` | baseline metastatic / locally advanced | 0/1 |
| `METALOC[1-6]` | metastatic involvement, 6 **masked** anatomical sites | 0/1 |
| `RECSTATUS[1-3]` | **masked** receptor statuses | 0 Negative, 1 Positive |
| `HISTGRAD` | histological grade | 1 well, 2 mod., 3 poor, 4 undiff., 99 Unknown |
| `AEACNRIB` | Ribociclib AE dose action (**masked**) | 1/2/blank |
| `SAECOUNT` + `SAESOC_[1-17]` + `SAEHLG_[1-41]` | serious adverse events; **masked** MedDRA SOC/HLG counts | HLG 13, 22 absent |
| `CTCCOUNT` + `CTCSOC_[1-17]` + `CTCHLG_[1-25]` | CTCAE grade ≥3 events; **masked** MedDRA SOC/HLG | blank when CTCCOUNT=0 |
| `MHCOUNT` + `MHSOC_[1-24]` + `MHHLG_[1-72]` | medical history; **masked** MedDRA SOC/HLG | blank when MHCOUNT=0 |
| `CMCOUNT` + `CMATC_[1-70]` | concomitant medications; **masked** WHO ATC counts | ATC 65 absent |
| `THERAPY[1-5]` | baseline combination therapy | 1 SERD (Fulvestrant), 2 non-steroidal AI (Anastrozole/Letrozole), 3 steroidal AI (Exemestane), 4 chemo, 5 GnRH (Goserelin) |
| `PROGRESS` | **target** event | 1 progression, 0 right-censored |
| `PROGRESSDAY` | **target** time | days to progression/censor, > 99 |

### Longitudinal tables (`train|test/<TABLE>.csv`, keyed by USUBJID, ≤ Day 99)

| Table | Columns | Meaning |
|---|---|---|
| `VS` | `VSTESTDAY, HRTRATE, DIABP, SYSBP, WEIGHT, HEIGHT` | sitting heart rate (bpm), diastolic/systolic BP (mmHg), weight (kg), height (cm) |
| `ECOG` | `ECOGDAY, ECOG` | performance status 0 (fully active) … 4 (disabled) |
| `ECG` | `ECGDAY, QTCFTIME, QTINTERV, QTINTERCAT, QRSINTERV, PRINTERV, RRINTERV, EGHEARTRAT` | QTcF (ms), uncorrected QT (ms), QT category (1 <480, 2 480–500, 3 >500 ms), QRS/PR intervals, RR (ms), ECG heart rate (bpm) |
| `QS1` | `QSDAY, SCORE1, SCORE2, SCORE3` | QLQ-C30: SCORE1 global health (↑better), SCORE2 functional (↑better), SCORE3 symptom burden (↑worse) |
| `QS2` | `QSDAY, SCORE4, SCORE5` | QLQ-BR23: SCORE4 breast symptom (↑worse), SCORE5 functional (↑better) |
| `PriorMED` | `PTMEDNAM, PTMEDSTARTDAY, PTMEDENDDAY, PTMEDSET, PTMEDBRESP, PTMEDREAS` | drug class (**masked** 1–6), start/end day, setting (1 adjuvant, 2 neoadjuvant, 3 other), best response (1 CR, 2 PR, 3 SD, 4 PD), stop reason (1 progression, 2 non-progression) |
| `PriorRAD` | `RADIOSTARTDAY, RADIOENDDAY, RADIOSET, RADIOLOC` | start/end day, setting, site (1 LN, 2 Breast, 3 Brain, 4 Thorax, 5 Abdomen, 6 Other) |
| `PriorSUR` | `SURGERYDAY, SURGERYRESIDIS` | surgery day, residual disease (0 No, 1 Yes, 98 NA, 99 Unknown) |

### Study-shift caveats (why the trial side is hard)

* Train contains **only `STUDYTYPE=2`**; `THERAPY5` and 59 study-specific alias columns are all-zero
  in train yet active for `STUDYTYPE=1` in the hidden test.
* `QRSINTERV` and `PRINTERV` are **always missing** for `STUDYTYPE=1` — hence we drop the whole QRS/PR
  block rather than leak study type through their missingness.
"""

FEATURE_DICT_MD = """## Engineered feature dictionary (the 581 design columns)

`build_features()` reduces the 8 longitudinal tables + 295 baseline columns to 558 features;
`build_design_v3()` adds clinical/physio/interaction blocks to reach **581**. Naming scheme:

**Longitudinal aggregation suffixes** — per `(table, variable)`: `{TABLE}_{VAR}_{agg}`
| suffix | meaning |
|---|---|
| `_first` / `_last` | first / last recorded value |
| `_mean`, `_min`, `_max`, `_std` | distribution across assessments |
| `_n` | number of measurements (recording count) |
| `_base` | baseline value (last on/before Day 0, else first) |
| `_change` | last − first |
| `_slope100` | per-100-day slope |
| `_twmean` | time-weighted mean (AUC / span) |
| `_lastday` / `_since_last` | day of last measurement / days since it (99 − lastday) |

**Structure / coverage** — `has_{TABLE}` (patient has ≥1 record), `n_missing_row` (per-patient
missing-count), uncoded-event residual counts (`SAE_uncoded_n`, …).

**Prior-therapy blocks** — `PM_` prior medication (n, n_unique_drug, drug/set/response/reason counts,
`first_start_day`, `last_end_day`, `since_last_end`, `duration_max`, `n_missing_end`); `PR_` prior
radiotherapy (n, set/site counts, `last_end_day`, `since_last_end`); `PS_` prior surgery (n,
`residis_*` counts, `last_day`, `since_last`).

**Clinical / physio / ordinal blocks (design_v3)** — ECOG trajectory (`ECOG_first/last/max/mean/n/
any_ge1/any_ge2/worsened/change`), BMI, baseline vitals, receptor phenotype, de-novo stage-4,
stage×meta interactions, ordinal encodings (`AGEGROUP_ord`, `*_ord`), and interaction terms
`{A}_x_{B}` (e.g. `METALOC4_x_MET_n_sites`).

**The 5-feature clinical panel** (v6 member) is *not* part of the 581 — it is `grade, ER, PR,
menostat, age` pulled straight from `HISTGRAD, RECSTATUS1, RECSTATUS2, MENOSTAT, AGEGROUP`.
"""


FINDINGS_MD = """## Findings & where to improve next

**1. Collinearity pruning (lowest-risk next step).** Drop the perfectly-redundant columns: keep one
`VS_HEIGHT_*`, one of `_first`/`_base` for baseline vitals, one of `_lastday`/`_since_last`, one of
each SOC/HLG pair, and one of each continuous/categorical twin (QTINTERV vs QTINTERCAT). Expect
~40–80 columns removed, no signal lost, and possibly a small lift to Coxnet/panel stability. Gate
it in repeated CV exactly like every other change.

**2. The importance ranking points at prior-therapy and metastatic-site signal** (PM/PR/PS timing,
METALOC4, STAGEINITDAY, adverse-event counts). These are already used, but *deeper* longitudinal
engineering of the prior-therapy trajectory (e.g. time-since-last-therapy relative to progression,
therapy-line counts) is the untapped direction with the most signal.

**3. The trial side is still the ceiling.** Train has no STUDYTYPE=1 patients; the leader's 0.72
edge is almost certainly there. Our only handles are the trial-proxy slice (validated in round 9 as
robust) and a separate trial model — both unverifiable before the deadline.

**Decision rule unchanged:** keep a change only if it improves repeated-CV full OOF *without*
degrading the trial-proxy slice; no leakage; offline-safe."""


def main():
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]

    new = []
    for i, c in enumerate(cells):
        if i in ANNOT:
            new.append(md(ANNOT[i]))
        new.append(c)
        if i == 6:    # after data loading -> raw data dictionary
            new.append(md(DATA_DICT_MD))
        if i == 21:   # after feature engineering -> engineered feature dictionary
            new.append(md(FEATURE_DICT_MD))

    new += [md(IMPORTANCE_MD), code(IMPORTANCE_CODE),
            md(COLLINEARITY_MD), code(COLLINEARITY_CODE),
            md(FINDINGS_MD)]

    for i, c in enumerate(new):
        c["id"] = f"cell-{i:02d}"

    nb["cells"] = new
    OUT.write_text(json.dumps(nb, indent=1))
    print("wrote", OUT, "| cells:", len(new))

    script = "\n\n".join("".join(c["source"]) for c in new if c["cell_type"] == "code")
    (ROOT / "notebooks" / "_smoke_test_review.py").write_text(script)
    print("wrote smoke-test script")


if __name__ == "__main__":
    main()
