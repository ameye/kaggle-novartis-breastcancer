"""Build the shareable Kaggle notebook (.ipynb) for the competition.

Self-contained: EDA, feature builder (from src/build_features.py) + round-2 extra features,
5-fold CV check with tuned XGBoost survival:cox / survival:aft, final blend, submission.csv
and a feature-importance audit. Works offline in the Kaggle CPU image and locally.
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

**EDA + Day-99 landmark survival model: XGBoost Cox + AFT rank blend (tuned, v2 features)**

[Competition](https://www.kaggle.com/competitions/novartis-breastcancer) · Featured Code Competition

Predict the relative risk of early disease progression from a patient's history and the first 99 days
of treatment. Submissions are scored by the **Domain-Stratified Harrell's Concordance Index**: Harrell's C
computed within each `STUDYTYPE` stratum (interventional trial vs observational registry) and averaged
50/50. Higher prediction = higher risk of progression.

## Contents

1. **Data** — dynamic loading (works on the 6-patient public placeholder and the hidden rerun cohort).
2. **Exploratory data analysis** — outcome structure, missingness, longitudinal coverage, key survival
   strata, univariate concordance ranking.
3. **Feature engineering** — patient-level features from the 291 baseline columns and 8 longitudinal /
   prior-therapy tables (all records ≤ Day 99), plus clinically motivated extra features (v2).
4. **Design matrix** — drop train-constant columns, one-hot the baseline categoricals, keep structural
   missingness as `NaN`.
5. **Validation** — 5-fold CV stratified on (event × follow-up quartile), pooled OOF Harrell C.
6. **Final model & submission** — tuned XGBoost `survival:cox` + `survival:aft`, rank-averaged.
7. **Interpretation** — gain-based feature-importance audit.

## How to use in the competition

1. Upload / create a notebook from this file on Kaggle.
2. Settings: **Internet: Off** (code-competition requirement).
3. *Add Input → Competition → Novartis - Breast Cancer Progression Prediction*.
4. **Run All** — the last code cell writes `submission.csv` (visible under *Output*).
5. *Submit to competition* → this kernel version, file `submission.csv`.

**Local 5-fold CV (train, STUDYTYPE = 2, n = 1,146, 606 events):** XGB-Cox 0.6226, XGB-AFT 0.6224,
rank blend **0.6249** pooled out-of-fold Harrell C (round-1 baseline models were 0.613 / 0.612).
Masking the 24 ECG QRS/PR features (always missing for `STUDYTYPE = 1`) leaves the blend at 0.6271 —
the model does not depend on them.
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
pd.set_option("display.width", 150)

try:  # display() in plain script (local smoke test) falls back to print
    from IPython.display import display
except Exception:  # pragma: no cover
    def display(x):
        print(x)

print("numpy", np.__version__, "| pandas", pd.__version__, "| xgboost", xgb.__version__)
'''))

cells.append(md("""## 1 · Data

The data path is discovered at runtime: on Kaggle the competition files live under `/kaggle/input/...`;
locally they live in `data/`. The public `test.csv` is a 6-patient placeholder — none of the code below
hardcodes row counts or IDs.
"""))
cells.append(code('''def find_data_root() -> Path:
    """Locate the competition data directory (train.csv + train/ tables)."""
    for c in sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True)):
        p = Path(c).parent
        if (p / "train").is_dir():
            return p
    # local runs: a notebook kernel starts in the notebook's folder, so also look in parent folders
    for c in [b / "data" for b in (Path.cwd(), *Path.cwd().parents)] + [Path("/opt/data/kaggle-novartis-breastcancer/data")]:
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
'''))

cells.append(md("""### 1.1 Metric and survival helpers

`c_index()` is the competition's Harrell C inside one stratum: higher `pred` = higher risk; ties count 0.5;
equal-time event pairs are excluded. It matches `lifelines.utils.concordance_index(time, -pred, event)`.
`km_curve()` is a small Kaplan–Meier estimator so no external survival package is needed.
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


def km_curve(time, event):
    """Kaplan-Meier survival curve: returns (times, survival) including t=0, S=1."""
    d = pd.DataFrame({"t": np.asarray(time, float), "e": np.asarray(event, int)}).sort_values("t")
    times, surv = [0.0], [1.0]
    s = 1.0
    for tt in np.sort(d.loc[d.e == 1, "t"].unique()):
        n_risk = int((d.t >= tt).sum())
        n_event = int(((d.t == tt) & (d.e == 1)).sum())
        s *= 1.0 - n_event / n_risk
        times.append(tt); surv.append(s)
    return np.array(times), np.array(surv)


def km_at(times, surv, x):
    return float(surv[max(0, np.searchsorted(times, x, side="right") - 1)])


def km_median(time, event):
    tt, ss = km_curve(time, event)
    m = ss <= 0.5
    return float(tt[np.argmax(m)]) if m.any() else float("nan")


print("helpers ready")
'''))

cells.append(md("## 2 · Exploratory data analysis\n\n### 2.1 Outcome structure and headline numbers"))
cells.append(code('''t_all = train_raw["PROGRESSDAY"].to_numpy(float)
e_all = train_raw["PROGRESS"].to_numpy(int)
km_t, km_s = km_curve(t_all, e_all)

print(f"patients: {len(train_raw):,} | events: {int(e_all.sum()):,} ({100 * e_all.mean():.1f}%) | censored: {int((1 - e_all).sum()):,}")
q = np.percentile(t_all, [10, 25, 50, 75, 90])
print("PROGRESSDAY: min %.0f | p10 %.0f | p25 %.0f | median %.0f | p75 %.0f | p90 %.0f | max %.0f"
      % (t_all.min(), *q, t_all.max()))
print(f"Kaplan-Meier median PFS: {km_median(t_all, e_all):.0f} days | 1-year PFS {100 * km_at(km_t, km_s, 365):.1f}% "
      f"| 2-year PFS {100 * km_at(km_t, km_s, 730):.1f}%")
print("missing cells in train.csv: %.1f%%" % (100 * train_raw.isna().to_numpy().mean()))
print("ALL features stop at Day 99; target minimum PROGRESSDAY =", t_all.min(), "(Day-99 landmark)")
'''))

cells.append(md("""### 2.2 Missingness is structural

The SOC / HLG count blocks (SAE, CTCAE ≥3, medical history) are blank by design when a patient has no coded
event, so missingness here means "no event", not "unknown". Concomitant medications (`CMATC`) are complete;
`AEACNRIB` is blank for most patients (no ribociclib dose action recorded).
"""))
cells.append(code('''blocks = {
    "baseline clinical": ["ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEINITDAY", "STAGEBSL",
                          "META", "LOC", "HISTGRAD"],
    "METALOC (6)": [f"METALOC{i}" for i in range(1, 7)],
    "RECSTATUS (3)": [f"RECSTATUS{i}" for i in range(1, 4)],
    "THERAPY (5)": [f"THERAPY{i}" for i in range(1, 6)],
    "AEACNRIB": ["AEACNRIB"],
    "SAE counts": ["SAECOUNT"] + [c for c in train_raw.columns if c.startswith(("SAESOC_", "SAEHLG_"))],
    "CTC counts": ["CTCCOUNT"] + [c for c in train_raw.columns if c.startswith(("CTCSOC_", "CTCHLG_"))],
    "MH counts": ["MHCOUNT"] + [c for c in train_raw.columns if c.startswith(("MHSOC_", "MHHLG_"))],
    "CM counts": ["CMCOUNT"] + [c for c in train_raw.columns if c.startswith("CMATC_")],
}
mb = pd.DataFrame({
    k: {"n_cols": len(v),
        "mean_missing_%": round(100 * train_raw[v].isna().to_numpy().mean(), 1),
        "% patients any missing": round(100 * train_raw[v].isna().any(axis=1).mean(), 1)}
    for k, v in blocks.items()
}).T
display(mb)

_zero_cols = [c for c in train_raw.columns if c not in ("USUBJID", "PROGRESS", "PROGRESSDAY")
              and pd.to_numeric(train_raw[c], errors="coerce").fillna(0).abs().sum() == 0]
_active_in_test = [c for c in _zero_cols if c in test_raw.columns
                   and pd.to_numeric(test_raw[c], errors="coerce").fillna(0).abs().sum() > 0]
print("all-zero train columns:", len(_zero_cols), "| active in the public test placeholder:", len(_active_in_test),
      _active_in_test)
'''))

cells.append(md("### 2.3 Longitudinal / prior-therapy table coverage"))
cells.append(code('''rows = []
for tname in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]:
    d = pd.read_csv(DATA / "train" / f"{tname}.csv", low_memory=False)
    daycol = [c for c in d.columns if c.endswith("DAY") or c == "VSTESTDAY"][0]
    rows.append({"table": tname, "patients": d["USUBJID"].nunique(),
                 "% of 1,146": round(100 * d["USUBJID"].nunique() / len(train_raw), 1),
                 "rows": len(d), "rows/patient": round(len(d) / d["USUBJID"].nunique(), 2),
                 "max day": d[daycol].max()})
display(pd.DataFrame(rows))
'''))

cells.append(md("### 2.4 Outcome distribution and survival strata"))
cells.append(code('''import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# (a) PROGRESSDAY by event status
bins = np.arange(0, 2650, 100)
axes[0, 0].hist([t_all[e_all == 1], t_all[e_all == 0]], bins=bins, stacked=True,
                color=["#D1495B", "#2E5EAA"], label=["Progressed", "Censored"], edgecolor="white", linewidth=0.4)
axes[0, 0].axvline(99, color="black", ls="--", lw=1)
axes[0, 0].set_title("PROGRESSDAY by event status")
axes[0, 0].set_xlabel("Days since baseline"); axes[0, 0].set_ylabel("Patients")
axes[0, 0].legend(fontsize=8, frameon=False)

# (b) overall Kaplan-Meier
axes[0, 1].step(km_t, km_s, where="post", color="#2E5EAA", lw=2)
axes[0, 1].axhline(0.5, color="black", ls=":", lw=0.8)
axes[0, 1].set_title(f"Kaplan-Meier — median {km_median(t_all, e_all):.0f} d")
axes[0, 1].set_xlabel("Days since baseline"); axes[0, 1].set_ylabel("Progression-free survival")
axes[0, 1].set_ylim(0, 1.02)


def _km_panel(ax, groups, title):
    for i, (lab, m) in enumerate(groups.items()):
        tt, ss = km_curve(t_all[m], e_all[m])
        ax.step(tt, ss, where="post", lw=1.8, label=f"{lab} (n={int(m.sum())})",
                color=["#2E5EAA", "#D1495B", "#7F9A65"][i % 3])
    ax.set_title(title); ax.set_xlabel("Days since baseline"); ax.set_ylabel("PFS")
    ax.set_ylim(0, 1.02); ax.legend(fontsize=8, frameon=False)


_km_panel(axes[0, 2], {"METALOC4=0": train_raw["METALOC4"].eq(0).to_numpy(),
                       "METALOC4=1": train_raw["METALOC4"].eq(1).to_numpy()},
          "KM by metastatic site 4")

pm_ids = set(pd.read_csv(DATA / "train" / "PriorMED.csv")["USUBJID"])
prior_any = train_raw["USUBJID"].isin(pm_ids).to_numpy()
_km_panel(axes[1, 0], {"No prior systemic": ~prior_any, "Any prior systemic": prior_any},
          "KM by prior systemic therapy")

eco = pd.read_csv(DATA / "train" / "ECOG.csv", low_memory=False).sort_values(["USUBJID", "ECOGDAY"])
eco_first = eco.groupby("USUBJID")["ECOG"].first()
base_ecog = train_raw["USUBJID"].map(eco_first)
_km_panel(axes[1, 1], {"ECOG 0": base_ecog.eq(0).to_numpy(), "ECOG >=1": base_ecog.ge(1).to_numpy()},
          "KM by first ECOG assessment")

# (f) age group event rate
er = train_raw.groupby("AGEGROUP")["PROGRESS"].mean()
age_lab = {1: "<50", 2: "50-59", 3: "60-69", 4: "70-79", 5: "80+"}
axes[1, 2].bar([age_lab.get(i, str(i)) for i in er.index], 100 * er.values, color="#2E5EAA")
axes[1, 2].set_title("Progression rate by age group"); axes[1, 2].set_ylabel("% progressed")
for i, v in enumerate(er.values):
    axes[1, 2].text(i, 100 * v + 1, f"{100 * v:.0f}%", ha="center", fontsize=8)

fig.suptitle("Novartis breast cancer — outcome and key survival strata", fontsize=13, fontweight="bold")
fig.tight_layout()
plt.show()

print(f"METALOC4=1 progression rate: {100 * train_raw.loc[train_raw.METALOC4 == 1, 'PROGRESS'].mean():.1f}% "
      f"vs {100 * train_raw.loc[train_raw.METALOC4 == 0, 'PROGRESS'].mean():.1f}% (METALOC4=0)")
print(f"Prior systemic therapy recorded: {100 * prior_any.mean():.1f}% of patients")
'''))

cells.append(md("### 2.5 Which baseline features carry univariate signal?"))
cells.append(code('''rows = []
for c in train_raw.columns:
    if c in ("USUBJID", "PROGRESS", "PROGRESSDAY", "STUDYTYPE"):
        continue
    s = pd.to_numeric(train_raw[c], errors="coerce")
    m = s.notna().to_numpy()
    if m.sum() < 50 or s[m].nunique() < 2:
        continue
    ci = c_index(s[m].to_numpy(), t_all[m], e_all[m])
    rows.append({"feature": c, "univariate C": round(max(ci, 1 - ci), 3),
                 "direction": "higher=risk" if ci >= 0.5 else "lower=risk",
                 "n": int(m.sum()), "missing_%": round(100 * (1 - m.mean()), 1)})

uni = pd.DataFrame(rows).sort_values("univariate C", ascending=False).reset_index(drop=True)
print(f"{len(uni)} features tested | median univariate C = {uni['univariate C'].median():.3f} "
      f"| features > 0.55: {(uni['univariate C'] > 0.55).sum()} | > 0.60: {(uni['univariate C'] > 0.60).sum()}")
display(uni.head(15))
'''))

cells.append(md("""### 2.6 What the EDA tells the modeller

- **Outcome.** 606/1,146 patients (52.9%) progress; censoring is 47.1%; median follow-up 772 days,
  Kaplan–Meier median PFS ≈ 1,108 days. Censoring is informative — stratify CV on event × follow-up time.
- **Study shift.** Train is 100% `STUDYTYPE = 2` (observational registry); the hidden test mixes
  `STUDYTYPE = 1` (~346 trial patients) and `STUDYTYPE = 2`. 60 train columns are all-zero (incl. `THERAPY5`
  and 59 study-specific alias columns); 4 of them are already non-zero in the 6-patient placeholder, so the
  hidden trial stratum activates them. They carry no learnable weight and are dropped. Conversely ECG
  `QRSINTERV`/`PRINTERV` are always missing for `STUDYTYPE = 1` — the model must not rely on them.
- **Missingness.** Structural, not random: SAE block 86.3% blank, CTC 67.6%, medical history 19.9%,
  `AEACNRIB` 54.2%; CM complete. Blank SOC/HLG = no coded event. Prior therapy is recorded for 54% of
  patients; "no prior therapy" is its own state (counts = 0, presence indicator kept).
- **Signal is weak and distributed.** Median univariate C ≈ 0.51; only a handful of features exceed 0.55;
  among raw baseline columns the strongest are `METALOC4` (C = 0.567; 68.9% vs 49.0%
  progression) and age group (0.554); engineered prior-therapy timing reaches ≈0.60. Prior-therapy count: 47% progress with 0 regimens vs 74% with 4+.
- **Early-window deterioration matters.** ECOG worsening over Days 0–99 (8.5% of patients): 68.2% progress
  vs 51.2%; ≥5% weight loss: 55.7% vs 52.5%; lower latest QLQ-C30 global health tracks worse survival.
- **Consequence.** Aggregate the longitudinal tables into first/last/baseline/change/slope/count features,
  encode prior-therapy timing explicitly, regularise heavily, and let many weak features contribute.
"""))

cells.append(md("""## 3 · Feature engineering

One row per patient. The same function is applied to train and test, so column order cannot drift.

- `VS` — heart rate, systolic/diastolic BP, weight, height: first/base/last/mean/min/max/std, change, slope.
- `ECOG` — first/last/max/mean, any ≥1 / ≥2, worsened flag, last assessment day.
- `ECG` — QTcF, QT, QRS, PR, RR, ECG heart rate summaries; QT interval categories.
- `QS1` / `QS2` — EORTC QLQ-C30 (SCORE1–3) and QLQ-BR23 (SCORE4–5) baseline/last/change/slope.
- `PriorMED` / `PriorRAD` / `PriorSUR` — number of regimens, drug-class counts, setting, best response,
  discontinuation reason, time since last regimen/RT/surgery.
- Baseline counts: SAE / CTCAE ≥3 / medical history / concomitant medication totals and masked
  MedDRA SOC/HLG & ATC count columns (structural blanks filled with 0 where the parent count is 0).
"""))
cells.append(code(feat_src))

cells.append(md("""### 3.1 Round-2 extra features (v2)

Clinically motivated additions derived from the engineered columns: number of metastatic sites, receptor
status count / missingness flags, ≥5% and ≥10% weight-loss flags, QTcF > 480/500 ms flags, recent prior
therapy (≤365/730 days) flags, prior-therapy span, log prior-therapy start, baseline ECOG ≥1, and a
row-level missingness count. In 5-fold CV these 14 features lift XGB-Cox 0.6128 → 0.6183 and
XGB-AFT 0.6122 → 0.6142 at the round-1 hyper-parameters.
"""))
cells.append(code('''def add_extra(X: pd.DataFrame) -> pd.DataFrame:
    """Additional clinically motivated features derived from the engineered table."""
    X = X.copy()
    met = [f"METALOC{i}" for i in range(1, 7)]
    if all(c in X for c in met):
        X["MET_n_sites"] = X[met].fillna(0).sum(axis=1)
    rec = ["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]
    if all(c in X for c in rec):
        allna = X[rec].isna().all(axis=1)
        X["REC_n_pos"] = X[rec].sum(axis=1, skipna=True).where(~allna)
        X["REC_any_missing"] = X[rec].isna().any(axis=1).astype(float)
        X["REC_all_missing"] = allna.astype(float)
    if {"VS_WEIGHT_change", "VS_WEIGHT_base"} <= set(X.columns):
        wl = X["VS_WEIGHT_change"] / X["VS_WEIGHT_base"] * 100
        X["VS_weight_loss_5pct"] = np.where(wl.notna(), (wl <= -5).astype(float), np.nan)
        X["VS_weight_loss_10pct"] = np.where(wl.notna(), (wl <= -10).astype(float), np.nan)
    if "ECG_QTCFTIME_max" in X:
        X["ECG_qtcf_gt480"] = np.where(X["ECG_QTCFTIME_max"].notna(),
                                        (X["ECG_QTCFTIME_max"] > 480).astype(float), np.nan)
        X["ECG_qtcf_gt500"] = np.where(X["ECG_QTCFTIME_max"].notna(),
                                        (X["ECG_QTCFTIME_max"] > 500).astype(float), np.nan)
    if {"PM_any_prior", "PM_since_last_end", "PM_first_start_day", "PM_last_end_day"} <= set(X.columns):
        prior = X["PM_any_prior"] == 1
        X["PM_recent_365"] = np.where(prior, (X["PM_since_last_end"] <= 365).astype(float), np.nan)
        X["PM_recent_730"] = np.where(prior, (X["PM_since_last_end"] <= 730).astype(float), np.nan)
        X["PM_span_days"] = X["PM_last_end_day"] - X["PM_first_start_day"]
        X["PM_early_log"] = np.log(np.clip(-X["PM_first_start_day"], 1, None))
    if "ECOG_first" in X:
        X["ECOG_base_ge1"] = np.where(X["ECOG_first"].notna(),
                                       (X["ECOG_first"] >= 1).astype(float), np.nan)
    X["n_missing_row"] = X.isna().sum(axis=1).astype(float)
    return X
'''))

cells.append(md("""## 4 · Design matrix

- Drop columns that are constant in train (71 columns: 60 all-zero including `THERAPY5` and study-specific
  alias columns, plus engineered constants).
- One-hot encode the 6 multi-level categoricals (`ETHNIC`, `AGEGROUP`, `STAGEINIT`, `STAGEBSL`,
  `HISTGRAD`, `MENOSTAT`) with an explicit missing level.
- Add the v2 extra features. Remaining missing values stay `NaN` — XGBoost handles them natively.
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

Xd = add_extra(Xd)
Xted = add_extra(Xted).reindex(columns=Xd.columns, fill_value=0)

print("engineered features:", train_feat.shape[1],
      "| dropped train-constant:", train_feat.shape[1] - len(keep),
      "| design columns:", Xd.shape[1])
print("train:", Xd.shape, "| test:", Xted.shape)
Xd.head(3)
'''))

cells.append(md("""## 5 · Validation and model

5-fold CV stratified on (event × follow-up-time quartile); pooled out-of-fold Harrell C. Hyper-parameters
were selected by a small grid over the same CV design (round 2): stronger regularisation (lower learning
rate, fewer columns per tree, smaller trees) gave the best results.

- **XGB-Cox:** `survival:cox`, eta 0.02, depth 3, colsample 0.2, subsample 0.9, min_child_weight 5,
  reg_lambda 1.0, 800 rounds.
- **XGB-AFT:** `survival:aft`, eta 0.02, depth 2, colsample 0.2, subsample 0.7, min_child_weight 15,
  reg_lambda 10.0, 800 rounds; risk = −predicted survival time.
- **Blend:** equal rank average.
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


def xgb_cox_predict(Xtr, t, e, Xva):
    """XGBoost survival:cox — higher output = higher hazard."""
    dtr = xgb.DMatrix(Xtr, label=np.where(e == 1, t, -t), missing=np.nan)
    bst = xgb.train(COX_PARAMS, dtr, num_boost_round=N_ROUNDS)
    return bst.predict(xgb.DMatrix(Xva, missing=np.nan))


def xgb_aft_predict(Xtr, t, e, Xva):
    """XGBoost survival:aft — risk = -predicted survival time."""
    dtr = xgb.DMatrix(Xtr, missing=np.nan)
    dtr.set_float_info("label_lower_bound", t.astype(float))
    dtr.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    bst = xgb.train(AFT_PARAMS, dtr, num_boost_round=N_ROUNDS)
    return -bst.predict(xgb.DMatrix(Xva, missing=np.nan))


print("model helpers ready")
'''))
cells.append(code('''t = y["PROGRESSDAY"].to_numpy(float)
e = y["PROGRESS"].to_numpy(int)
X = Xd.to_numpy(float)

folds = make_folds(t, e, n_splits=5, seed=SEED)
oof_cox = np.zeros(len(X))
oof_aft = np.zeros(len(X))
fold_blend = []

for k, (tr, va) in enumerate(folds):
    oof_cox[va] = xgb_cox_predict(X[tr], t[tr], e[tr], X[va])
    oof_aft[va] = xgb_aft_predict(X[tr], t[tr], e[tr], X[va])
    bk = 0.5 * rankdata(oof_cox[va]) + 0.5 * rankdata(oof_aft[va])
    fold_blend.append(c_index(bk, t[va], e[va]))
    print(f"fold {k}: n={len(va)} | cox={c_index(oof_cox[va], t[va], e[va]):.4f} "
          f"| aft={c_index(oof_aft[va], t[va], e[va]):.4f} | blend={fold_blend[-1]:.4f}")

blend_oof = 0.5 * rankdata(oof_cox) / len(X) + 0.5 * rankdata(oof_aft) / len(X)
print(f"\\nPOOLED OOF Harrell C — XGB-Cox {c_index(oof_cox, t, e):.4f} | XGB-AFT {c_index(oof_aft, t, e):.4f} "
      f"| rank blend {c_index(blend_oof, t, e):.4f} (fold SD {np.std(fold_blend):.4f})")
'''))

cells.append(md("""### 5.1 Shift robustness check

`QRSINTERV` and `PRINTERV` (and their derived features) are always missing for `STUDYTYPE = 1` in the hidden
test. Masking all 24 of those features to `NaN` before training/validation leaves the blend score
essentially unchanged (0.6249 → 0.6271), confirming the ranking does not depend on them.
"""))
cells.append(code('''qrs_pr = [i for i, c in enumerate(Xd.columns) if ("QRSINTERV" in c or "PRINTERV" in c)]
Xm = X.copy()
Xm[:, qrs_pr] = np.nan

oof_m = np.zeros(len(X))
for tr, va in folds:
    pc = xgb_cox_predict(Xm[tr], t[tr], e[tr], Xm[va])
    pa = xgb_aft_predict(Xm[tr], t[tr], e[tr], Xm[va])
    oof_m[va] = 0.5 * rankdata(pc) + 0.5 * rankdata(pa)
print(f"masked {len(qrs_pr)} QRS/PR features -> blend OOF C = {c_index(oof_m, t, e):.4f}")
'''))

cells.append(md("""## 6 · Final model and submission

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

cells.append(md("""## 7 · Interpretation — what drives the risk ranking

XGBoost gain importance from the full-data Cox model, aggregated by feature block and ranked. Gain is spread
thinly across hundreds of features (no single feature exceeds ~0.8% of total gain), which is the quantitative
version of the EDA finding that no univariate feature is strong.
"""))
cells.append(code('''dtr_full = xgb.DMatrix(X, label=np.where(e == 1, t, -t), missing=np.nan, feature_names=list(Xd.columns))
bst_full = xgb.train(COX_PARAMS, dtr_full, num_boost_round=N_ROUNDS)
gain = pd.Series(bst_full.get_score(importance_type="gain")).sort_values(ascending=False)
gain_share = gain / gain.sum()


def block_of(col):
    for pre, name in [("VS_", "vitals"), ("ECG_", "ECG"), ("ECOG", "ECOG"), ("QS1_", "QoL"),
                      ("QS2_", "QoL"), ("PM_", "prior therapy"), ("PR_", "prior therapy"),
                      ("PS_", "prior therapy")]:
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
ax.set_title("Top-20 features by XGBoost gain (full-train Cox model)")
fig.tight_layout()
plt.show()

print("top 10 features:", list(gain_share.head(10).index))
'''))

cells.append(md("""## 8 · Notes and design decisions

- **Study shift.** Train is 100% `STUDYTYPE = 2`. Hidden trial patients (`STUDYTYPE = 1`) activate the
  dropped zero columns and lose ECG QRS/PR; the model never relied on the former (dropped) and is
  insensitive to the latter (masking check above).
- **Structural missingness.** Prior-therapy counts are 0 where there is no `PriorMED` record (presence
  indicator kept); SOC/HLG blocks are zero-filled only where the parent count is 0, otherwise left `NaN`.
- **CV design.** Folds stratified on (event × follow-up-time quartile). No preprocessing is fit outside
  the folds (XGB uses native missing handling).
- **Why these hyper-parameters.** Round-2 grid search over depth (2–4), eta (0.02–0.05), colsample
  (0.2–0.6), subsample (0.7–0.9), min_child_weight (5–20) and l2 (1–10) showed that stronger
  regularisation helps on 1,146 rows: blend CV 0.6150 → 0.6249.
- Code, EDA figures and the full modelling report: https://github.com/ameye/kaggle-novartis-breastcancer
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

# plain-script copy of the code cells for a local smoke test
script = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
(ROOT / "notebooks" / "_smoke_test_notebook.py").write_text(script)
print("wrote smoke-test script")
