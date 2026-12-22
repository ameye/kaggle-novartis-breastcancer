import sys as _sys, subprocess as _sp, glob as _g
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


import glob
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


def find_data_root() -> Path:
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


def c_index(pred, time, event):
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


t_all = train_raw["PROGRESSDAY"].to_numpy(float)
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


blocks = {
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


rows = []
for tname in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]:
    d = pd.read_csv(DATA / "train" / f"{tname}.csv", low_memory=False)
    daycol = [c for c in d.columns if c.endswith("DAY") or c == "VSTESTDAY"][0]
    rows.append({"table": tname, "patients": d["USUBJID"].nunique(),
                 "% of 1,146": round(100 * d["USUBJID"].nunique() / len(train_raw), 1),
                 "rows": len(d), "rows/patient": round(len(d) / d["USUBJID"].nunique(), 2),
                 "max day": d[daycol].max()})
display(pd.DataFrame(rows))


import matplotlib.pyplot as plt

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


rows = []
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


"""Patient-level feature engineering for the Novartis breast-cancer competition.

Inputs:  data/train.csv, data/test.csv and the train/ + test/ longitudinal tables
Outputs: pandas DataFrame indexed by USUBJID with:
           - all baseline columns from train.csv / test.csv (without targets)
           - engineered longitudinal features from VS, ECOG, ECG, QS1, QS2
           - engineered prior-therapy features from PriorMED, PriorRAD, PriorSUR

The same code path is used for train and test so the feature order cannot drift.
Longitudinal aggregations use only records with day <= 99 (the landmark).
"""

from pathlib import Path

import numpy as np
import pandas as pd

TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
DAY_COL = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
# EDA-driven physiological plausibility bounds applied before aggregation (winsorisation)
CLIP_RANGES = {
    "VS": {"HRTRATE": (30, 200), "DIABP": (30, 160), "SYSBP": (60, 260)},
    "ECG": {"QTCFTIME": (300, 600), "RRINTERV": (300, 2000)},
}
# Sentinel codes that mean "unknown/other" and must not be treated as numeric magnitudes
SENTINELS = {"HISTGRAD": [99], "STAGEINIT": [97, 98, 99], "STAGEBSL": [97, 98, 99]}


def _safe_slope(x, t):
    if len(x) < 2 or np.all(t == t[0]):
        return np.nan
    return float(np.polyfit(t, x, 1)[0])


def _auc_features(df: pd.DataFrame, time_col: str, value_cols: list[str], prefix: str):
    """Time-weighted trapezoidal mean over each patient's assessment window (Days 0-99)."""
    trapz = getattr(np, "trapezoid", None) or np.trapz
    out = {}
    for v in value_cols:
        if v not in df.columns:
            continue
        sub = df[["USUBJID", time_col, v]].dropna(subset=[v]).sort_values(["USUBJID", time_col])

        def _twmean(d):
            x = d[time_col].to_numpy(float)
            y = d[v].to_numpy(float)
            if len(y) == 0:
                return np.nan
            if len(x) < 2 or x[-1] == x[0]:
                return float(np.mean(y))
            return float(trapz(y, x) / (x[-1] - x[0]))

        out[f"{prefix}_{v}_twmean"] = sub.groupby("USUBJID").apply(_twmean, include_groups=False)
    return pd.DataFrame(out)


def _agg_long(df: pd.DataFrame, time_col: str, value_cols: list[str], prefix: str):
    """Per-patient longitudinal aggregations: last/first/mean/min/max/std/slope/change."""
    out = {}
    for v in value_cols:
        if v not in df.columns:
            continue
        sub = df[["USUBJID", time_col, v]].dropna(subset=[v]).sort_values(["USUBJID", time_col])
        g = sub.groupby("USUBJID")[v]
        feats = {
            f"{prefix}_{v}_first": g.first(),
            f"{prefix}_{v}_last": g.last(),
            f"{prefix}_{v}_mean": g.mean(),
            f"{prefix}_{v}_min": g.min(),
            f"{prefix}_{v}_max": g.max(),
            f"{prefix}_{v}_std": g.std(),
            f"{prefix}_{v}_n": g.size(),
        }
        # baseline = last value recorded on or before day 0, else first value
        pre = sub[sub[time_col] <= 0].groupby("USUBJID")[v].last()
        feats[f"{prefix}_{v}_base"] = pre
        agg = pd.DataFrame(feats)
        agg[f"{prefix}_{v}_base"] = agg[f"{prefix}_{v}_base"].fillna(agg[f"{prefix}_{v}_first"])
        agg[f"{prefix}_{v}_change"] = agg[f"{prefix}_{v}_last"] - agg[f"{prefix}_{v}_base"]
        # slope per 100 days
        var = sub.groupby("USUBJID").apply(
            lambda d: _safe_slope(d[v].to_numpy(dtype=float), d[time_col].to_numpy(dtype=float)),
            include_groups=False,
        )
        agg[f"{prefix}_{v}_slope100"] = var * 100.0
        # last assessment day relative to Day 99
        lastday = sub.groupby("USUBJID")[time_col].last()
        agg[f"{prefix}_{v}_lastday"] = lastday
        agg[f"{prefix}_{v}_since_last"] = 99.0 - lastday
        for c in agg.columns:
            out[c] = agg[c]
    return pd.DataFrame(out)


def _prior_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = {}
    # ---- Prior systemic therapy
    pm = tables["PriorMED"].copy()
    if len(pm):
        g = pm.groupby("USUBJID")
        out["PM_n"] = g.size()
        out["PM_n_unique_drug"] = g["PTMEDNAM"].nunique()
        for k in sorted(pm["PTMEDNAM"].dropna().unique()):
            out[f"PM_drug_{int(k)}_n"] = pm[pm["PTMEDNAM"] == k].groupby("USUBJID").size()
        out["PM_any_prior"] = 1.0
        for s in sorted(pm["PTMEDSET"].dropna().unique()):
            out[f"PM_set_{int(s)}_n"] = pm[pm["PTMEDSET"] == s].groupby("USUBJID").size()
        for b in [1, 2, 3, 4]:
            out[f"PM_bresp_{b}_n"] = pm[pm["PTMEDBRESP"] == b].groupby("USUBJID").size()
        out["PM_reas_prog_n"] = pm[pm["PTMEDREAS"] == 1].groupby("USUBJID").size()
        out["PM_reas_nonprog_n"] = pm[pm["PTMEDREAS"] == 2].groupby("USUBJID").size()
        # recency: days since most recent regimen end (negative = before baseline)
        out["PM_last_end_day"] = g["PTMEDENDDAY"].max()
        out["PM_since_last_end"] = -out["PM_last_end_day"]
        out["PM_first_start_day"] = g["PTMEDSTARTDAY"].min()
        out["PM_duration_max"] = g.apply(lambda d: (d["PTMEDENDDAY"] - d["PTMEDSTARTDAY"]).max(), include_groups=False)
        out["PM_n_missing_end"] = pm["PTMEDENDDAY"].isna().groupby(pm["USUBJID"]).sum()
    # ---- Prior radiotherapy
    pr = tables["PriorRAD"].copy()
    if len(pr):
        g = pr.groupby("USUBJID")
        out["PR_n"] = g.size()
        out["PR_any"] = 1.0
        for s in sorted(pr["RADIOSET"].dropna().unique()):
            out[f"PR_set_{int(s)}_n"] = pr[pr["RADIOSET"] == s].groupby("USUBJID").size()
        for l in sorted(pr["RADIOLOC"].dropna().unique()):
            out[f"PR_loc_{int(l)}_n"] = pr[pr["RADIOLOC"] == l].groupby("USUBJID").size()
        out["PR_last_end_day"] = g["RADIOENDDAY"].max()
        out["PR_since_last_end"] = -out["PR_last_end_day"]
    # ---- Prior surgery
    ps = tables["PriorSUR"].copy()
    if len(ps):
        g = ps.groupby("USUBJID")
        out["PS_n"] = g.size()
        out["PS_any"] = 1.0
        for s in sorted(ps["SURGERYRESIDIS"].dropna().unique()):
            out[f"PS_residis_{int(s)}_n"] = ps[ps["SURGERYRESIDIS"] == s].groupby("USUBJID").size()
        out["PS_last_day"] = g["SURGERYDAY"].max()
        out["PS_since_last"] = -out["PS_last_day"]
    return pd.DataFrame(out)


def _ecog_features(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    if len(df):
        df = df.sort_values(["USUBJID", "ECOGDAY"]).reset_index(drop=True)
        g = df.groupby("USUBJID")["ECOG"]
        out["ECOG_first"] = g.first()
        out["ECOG_last"] = g.last()
        out["ECOG_max"] = g.max()
        out["ECOG_mean"] = g.mean()
        out["ECOG_n"] = g.size()
        out["ECOG_any_ge2"] = df.assign(f=(df["ECOG"] >= 2).astype(float)).groupby("USUBJID")["f"].max()
        out["ECOG_any_ge1"] = df.assign(f=(df["ECOG"] >= 1).astype(float)).groupby("USUBJID")["f"].max()
        out["ECOG_worsened"] = (out["ECOG_last"] - out["ECOG_first"]).clip(lower=0) > 0
        out["ECOG_worsened"] = out["ECOG_worsened"].astype(float)
        out["ECOG_change"] = out["ECOG_last"] - out["ECOG_first"]
        out["ECOG_lastday"] = df.sort_values(["USUBJID", "ECOGDAY"]).groupby("USUBJID")["ECOGDAY"].last()
    return pd.DataFrame(out)


def _css_features(df: pd.DataFrame) -> pd.DataFrame:
    """QS1 / QS2 extra: ever-worsened, mean of available, last day."""
    out = {}
    if len(df):
        g = df.groupby("USUBJID")["QSDAY"]
        out["QS_lastday"] = g.max()
        out["QS_n"] = g.size()
    return pd.DataFrame(out)


def build_patient_table(root: str | Path, split: str) -> pd.DataFrame:
    """Build the patient-level table (features only, no targets) for one split."""
    root = Path(root)
    base = pd.read_csv(root / f"{split}.csv", low_memory=False)
    for col, vals in SENTINELS.items():
        if col in base.columns:
            base[col] = base[col].replace(vals, np.nan)
    tables = {t: pd.read_csv(root / split / f"{t}.csv", low_memory=False) for t in TABLES}
    for t, ranges in CLIP_RANGES.items():
        for col, (lo, hi) in ranges.items():
            if col in tables[t].columns:
                tables[t][col] = pd.to_numeric(tables[t][col], errors="coerce").clip(lo, hi)
    parts = [base.set_index("USUBJID")]

    for t in ["VS", "ECG", "QS1", "QS2"]:
        df = tables[t]
        if len(df):
            dcol = DAY_COL[t]
            df = df[df[dcol] <= 99].copy()
            vcols = [c for c in df.columns if c not in ("USUBJID", dcol)]
            parts.append(_agg_long(df, dcol, vcols, t))
            if t == "VS":
                parts.append(_auc_features(df, dcol, ["WEIGHT", "SYSBP", "HRTRATE"], "VS"))
            elif t == "ECG":
                parts.append(_auc_features(df, dcol, ["QTCFTIME"], "ECG"))
            elif t == "QS1":
                parts.append(_auc_features(df, dcol, ["SCORE1", "SCORE3"], "QS1"))
    parts.append(_ecog_features(tables["ECOG"]))
    parts.append(_auc_features(tables["ECOG"].sort_values(["USUBJID", "ECOGDAY"]), "ECOGDAY", ["ECOG"], "ECOG"))
    parts.append(_css_features(pd.concat([tables["QS1"], tables["QS2"]], axis=0, ignore_index=True)))

    # coverage indicators (1 = patient has at least one record in the table)
    for t in TABLES:
        s = tables[t].groupby("USUBJID").size().gt(0).astype(float).rename(f"has_{t}")
        parts.append(s.to_frame())
    parts.append(_prior_features(tables))

    out = pd.concat(parts, axis=1)
    # Harmonise: baseline columns come from base; engineered columns may be missing patients (no record)
    out = out.reindex(base["USUBJID"].to_numpy())
    out.index.name = "USUBJID"
    # Patients absent from a prior-therapy table have zero regimens (not unknown): fill count-type
    # columns with 0; timing columns stay NaN and are covered by the has_Prior* indicators.
    prior_count_cols = [c for c in out.columns
                        if c.startswith(("PM_", "PR_", "PS_"))
                        and (c.endswith("_n") or c in ("PM_any_prior", "PR_any", "PS_any"))]
    out[prior_count_cols] = out[prior_count_cols].fillna(0.0)
    # Structural blanks in event-count blocks: blank SOC/HLG means zero coded events where the
    # parent count is zero. Keep them NaN where the parent count is >0 (uncoded rare terms).
    for pre, cnt in [("SAESOC_", "SAECOUNT"), ("SAEHLG_", "SAECOUNT"),
                     ("CTCSOC_", "CTCCOUNT"), ("CTCHLG_", "CTCCOUNT"),
                     ("MHSOC_", "MHCOUNT"), ("MHHLG_", "MHCOUNT")]:
        cols = [c for c in out.columns if c.startswith(pre)]
        if cols and cnt in out.columns:
            zero_mask = out[cnt].fillna(0) == 0
            out.loc[zero_mask, cols] = out.loc[zero_mask, cols].fillna(0.0)
    # Uncoded-event residual counts: parent total minus the coded SOC categories (>0 only when the
    # parent count is positive but the SOC block is blank/partial — rare MedDRA terms pruned)
    for pre, cnt, name in [("SAESOC_", "SAECOUNT", "SAE_uncoded_n"),
                           ("CTCSOC_", "CTCCOUNT", "CTC_uncoded_n"),
                           ("MHSOC_", "MHCOUNT", "MH_uncoded_n")]:
        cols = [c for c in out.columns if c.startswith(pre)]
        if cols and cnt in out.columns:
            soc_sum = out[cols].fillna(0.0).sum(axis=1)
            out[name] = (out[cnt].fillna(0.0) - soc_sum).clip(lower=0.0)
    return out


def build_datasets(root: str | Path):
    """Return (train_X, y, test_X) with y = DataFrame(PROGRESS, PROGRESSDAY, STUDYTYPE)."""
    root = Path(root)
    tr_base = pd.read_csv(root / "train.csv", low_memory=False)
    y = tr_base.set_index("USUBJID")[["PROGRESS", "PROGRESSDAY", "STUDYTYPE"]].copy()
    train = build_patient_table(root, "train")
    test = build_patient_table(root, "test")
    # Align columns: union, test is the authoritative feature set (no targets)
    feats = [c for c in train.columns if c not in ("PROGRESS", "PROGRESSDAY")]
    test = test.reindex(columns=feats)
    train = train[feats]
    # Prior-therapy count columns absent from one split must be 0 (no regimens), not NaN.
    count_cols = [c for c in feats
                  if c.startswith(("PM_", "PR_", "PS_"))
                  and (c.endswith("_n") or c in ("PM_any_prior", "PR_any", "PS_any"))]
    count_cols += [c for c in ("SAE_uncoded_n", "CTC_uncoded_n", "MH_uncoded_n") if c in feats]
    train[count_cols] = train[count_cols].fillna(0.0)
    test[count_cols] = test[count_cols].fillna(0.0)
    return train, y, test


"""Design matrix v3: hygiene, extra clinical/physiological blocks, and shift-safe options.

All feature construction is deterministic per patient (no target usage), so it can be applied
to train and test alike without leakage. Fitting only happens in the CV model wrappers.
"""

from pathlib import Path

import numpy as np
import pandas as pd


CATS_BASE = ["ETHNIC", "AGEGROUP", "STAGEINIT", "STAGEBSL", "HISTGRAD", "MENOSTAT"]
ORDINAL_COLS = ["AGEGROUP", "STAGEINIT", "STAGEBSL", "HISTGRAD"]
SCHEDULE_SUFFIXES = ("_lastday", "_since_last")
SCHEDULE_COUNT_PREFIXES = ("VS_", "ECG_", "QS1_", "QS2_", "ECOG_", "QS_")


def _flag(cond, defined):
    """0/1 flag, NaN where the underlying quantity is undefined."""
    return np.where(defined, cond.astype(float), np.nan)


def add_v2_extra(X: pd.DataFrame) -> pd.DataFrame:
    """Round-2 clinical features (kept for comparability)."""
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
        X["VS_weight_loss_5pct"] = _flag(wl <= -5, wl.notna())
        X["VS_weight_loss_10pct"] = _flag(wl <= -10, wl.notna())
    if "ECG_QTCFTIME_max" in X:
        X["ECG_qtcf_gt480"] = _flag(X["ECG_QTCFTIME_max"] > 480, X["ECG_QTCFTIME_max"].notna())
        X["ECG_qtcf_gt500"] = _flag(X["ECG_QTCFTIME_max"] > 500, X["ECG_QTCFTIME_max"].notna())
    if {"PM_any_prior", "PM_since_last_end", "PM_first_start_day", "PM_last_end_day"} <= set(X.columns):
        prior = X["PM_any_prior"] == 1
        X["PM_recent_365"] = _flag(X["PM_since_last_end"] <= 365, prior)
        X["PM_recent_730"] = _flag(X["PM_since_last_end"] <= 730, prior)
        X["PM_span_days"] = X["PM_last_end_day"] - X["PM_first_start_day"]
        X["PM_early_log"] = np.log(np.clip(-X["PM_first_start_day"], 1, None))
    if "ECOG_first" in X:
        X["ECOG_base_ge1"] = _flag(X["ECOG_first"] >= 1, X["ECOG_first"].notna())
    X["n_missing_row"] = X.isna().sum(axis=1).astype(float)
    return X


def add_clinical(X: pd.DataFrame) -> pd.DataFrame:
    """Oncology / endocrine-resistance / interaction block (Phase 2.2)."""
    X = X.copy()
    met = [f"METALOC{i}" for i in range(1, 7)]
    if "MET_n_sites" not in X and all(c in X for c in met):
        X["MET_n_sites"] = X[met].fillna(0).sum(axis=1)
    # de novo stage IV: metastatic at diagnosis (stage IV at initial diagnosis, recent staging)
    if {"STAGEINIT", "STAGEINITDAY"} <= set(X.columns):
        X["de_novo_stage4"] = _flag((X["STAGEINIT"] == 8) & (X["STAGEINITDAY"] > -90),
                                    X["STAGEINIT"].notna() & X["STAGEINITDAY"].notna())
    # disease-free / treatment-free interval proxies (days)
    if {"PM_first_start_day", "STAGEINITDAY"} <= set(X.columns):
        X["GAP_dx_to_PM_first"] = X["PM_first_start_day"] - X["STAGEINITDAY"]
    if {"PM_first_start_day", "PS_last_day"} <= set(X.columns):
        X["GAP_PS_to_PM"] = X["PM_first_start_day"] - X["PS_last_day"]
    if {"PS_last_day", "STAGEINITDAY"} <= set(X.columns):
        X["GAP_dx_to_PS"] = X["PS_last_day"] - X["STAGEINITDAY"]
    # endocrine resistance: prior therapy ended within 365 days, started in adjuvant setting
    if {"PM_since_last_end", "PM_set_1_n"} <= set(X.columns):
        prior = X["PM_any_prior"] == 1 if "PM_any_prior" in X else X["PM_n"] > 0
        X["PM_endo_resistant"] = _flag((X["PM_set_1_n"] > 0) & (X["PM_since_last_end"] <= 365), prior)
    # backbone-by-history interactions
    for th in ["THERAPY1", "THERAPY2"]:
        if th not in X:
            continue
        for f in ["PM_any_prior", "PM_n", "PM_since_last_end", "PM_drug_2_n", "PM_drug_5_n"]:
            if f in X.columns:
                X[f"{th}_x_{f}"] = X[th].astype(float) * X[f].astype(float)
    # METALOC4 interactions
    if "METALOC4" in X:
        for f in ["MET_n_sites", "RECSTATUS2", "AGEGROUP", "PM_since_last_end"]:
            if f in X.columns:
                X[f"METALOC4_x_{f}"] = X["METALOC4"].astype(float) * X[f].astype(float)
    # joint 3-receptor phenotype tuple (string categorical, one-hot encoded later)
    rec = ["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]
    if all(c in X for c in rec):
        parts = []
        for c in rec:
            parts.append(X[c].map({0.0: "0", 1.0: "1"}).fillna("m"))
        X["REC_pheno"] = parts[0] + "_" + parts[1] + "_" + parts[2]
    return X


def add_physio(X: pd.DataFrame) -> pd.DataFrame:
    """Physiological and longitudinal trajectory composites (Phase 2.3)."""
    X = X.copy()
    # BMI
    if {"VS_WEIGHT_base", "VS_HEIGHT_base"} <= set(X.columns):
        hb = X["VS_HEIGHT_base"] / 100.0
        X["BMI_base"] = X["VS_WEIGHT_base"] / (hb ** 2)
        X["BMI_last"] = X["VS_WEIGHT_last"] / ((X["VS_HEIGHT_last"] / 100.0) ** 2)
        X["BMI_change"] = X["BMI_last"] - X["BMI_base"]
        X["BMI_pct_change"] = 100 * X["BMI_change"] / X["BMI_base"]
    # haemodynamic composites
    if {"VS_HRTRATE_base", "VS_SYSBP_base"} <= set(X.columns):
        X["SI_base"] = X["VS_HRTRATE_base"] / X["VS_SYSBP_base"]
        X["SI_last"] = X["VS_HRTRATE_last"] / X["VS_SYSBP_last"]
        X["SI_change"] = X["SI_last"] - X["SI_base"]
    if {"VS_SYSBP_base", "VS_DIABP_base"} <= set(X.columns):
        pp_b = X["VS_SYSBP_base"] - X["VS_DIABP_base"]
        pp_l = X["VS_SYSBP_last"] - X["VS_DIABP_last"]
        X["PP_base"] = pp_b
        X["PP_last"] = pp_l
        X["PP_change"] = pp_l - pp_b
        X["MAP_base"] = X["VS_DIABP_base"] + pp_b / 3.0
        X["MAP_last"] = X["VS_DIABP_last"] + pp_l / 3.0
        X["MAP_change"] = X["MAP_last"] - X["MAP_base"]
    # QTcF delta and clinical hold flags (ribociclib ECG monitoring)
    if {"ECG_QTCFTIME_max", "ECG_QTCFTIME_base"} <= set(X.columns):
        d = X["ECG_QTCFTIME_max"] - X["ECG_QTCFTIME_base"]
        X["ECG_qtcf_delta"] = d
        X["ECG_qtcf_hold30"] = _flag(d >= 30, d.notna())
        X["ECG_qtcf_hold60"] = _flag(d >= 60, d.notna())
    # EORTC MID deterioration flags (10-point change) and symptom-to-function ratio
    if "QS1_SCORE1_change" in X:
        X["QS1_SCORE1_drop10"] = _flag(X["QS1_SCORE1_change"] <= -10, X["QS1_SCORE1_change"].notna())
    if "QS1_SCORE2_change" in X:
        X["QS1_SCORE2_drop10"] = _flag(X["QS1_SCORE2_change"] <= -10, X["QS1_SCORE2_change"].notna())
    if "QS1_SCORE3_change" in X:
        X["QS1_SCORE3_rise10"] = _flag(X["QS1_SCORE3_change"] >= 10, X["QS1_SCORE3_change"].notna())
    if {"QS1_SCORE3_last", "QS1_SCORE1_last"} <= set(X.columns):
        X["QS1_symptom_func_ratio"] = X["QS1_SCORE3_last"] / (X["QS1_SCORE1_last"] + 1.0)
    # composite early-deterioration frailty score (fixed-threshold flags; missing = 0)
    comps = []
    if "ECOG_worsened" in X:
        comps.append(X["ECOG_worsened"].fillna(0))
    if "VS_weight_loss_5pct" in X:
        comps.append(X["VS_weight_loss_5pct"].fillna(0))
    if "QS1_SCORE1_drop10" in X:
        comps.append(X["QS1_SCORE1_drop10"].fillna(0))
    if "QS1_SCORE3_rise10" in X:
        comps.append(X["QS1_SCORE3_rise10"].fillna(0))
    if "CTCCOUNT" in X:
        comps.append((X["CTCCOUNT"] >= 1).astype(float))
    if comps:
        X["frailty_score"] = np.sum(comps, axis=0)
    return X


def _onehot(X, Xte, col):
    cats = sorted(set(X[col].dropna().unique()) | set(Xte[col].dropna().unique()))
    dd = pd.get_dummies(pd.Categorical(X[col], categories=cats), prefix=col, dummy_na=True)
    dd.index = X.index
    dt = pd.get_dummies(pd.Categorical(Xte[col], categories=cats), prefix=col, dummy_na=True)
    dt.index = Xte.index
    X = pd.concat([X.drop(columns=[col]), dd], axis=1)
    Xte = pd.concat([Xte.drop(columns=[col]), dt.reindex(columns=dd.columns, fill_value=0)], axis=1)
    return X, Xte


def build_design_v3(root="data", drop_qrs_pr=True, drop_schedule=False, prune_min=0,
                    use_ordinal=True, use_clinical=True, use_physio=True, use_v2=True):
    """Build train/test design matrices. Returns (Xd, y, Xted, info)."""
    X, y, Xte = build_datasets(Path(root) if not isinstance(root, Path) else root)
    Xte = Xte.reindex(columns=X.columns)
    if use_v2:
        X, Xte = add_v2_extra(X), add_v2_extra(Xte)
    if use_clinical:
        X, Xte = add_clinical(X), add_clinical(Xte)
    if use_physio:
        X, Xte = add_physio(X), add_physio(Xte)
    Xte = Xte.reindex(columns=X.columns, fill_value=0)

    info = {"dropped_const": [], "dropped_qrs_pr": [], "dropped_schedule": [], "dropped_sparse": []}
    if drop_qrs_pr:
        cols = [c for c in X.columns if ("QRSINTERV" in c or "PRINTERV" in c)]
        X, Xte = X.drop(columns=cols), Xte.drop(columns=cols)
        info["dropped_qrs_pr"] = cols
    if drop_schedule:
        cols = [c for c in X.columns
                if c == "n_missing_row" or c.startswith("has_")
                or c.endswith(SCHEDULE_SUFFIXES)
                or (c.endswith("_n") and c.startswith(SCHEDULE_COUNT_PREFIXES))
                or c in ("ECOG_lastday", "QS_lastday")]
        cols = [c for c in cols if c in X.columns]
        X, Xte = X.drop(columns=cols), Xte.drop(columns=cols)
        info["dropped_schedule"] = cols
    nun = X.nunique(dropna=True)
    const = nun[nun <= 1].index.tolist()
    X, Xte = X.drop(columns=const), Xte.drop(columns=const)
    info["dropped_const"] = const
    if prune_min > 0:
        active = ((X.notna()) & (X != 0)).sum(axis=0)
        sparse = active[active < prune_min].index.tolist()
        X, Xte = X.drop(columns=sparse), Xte.drop(columns=sparse)
        info["dropped_sparse"] = sparse
    if use_ordinal:
        for c in ORDINAL_COLS:
            if c in X.columns:
                X[f"{c}_ord"] = pd.to_numeric(X[c], errors="coerce")
                Xte[f"{c}_ord"] = pd.to_numeric(Xte[c], errors="coerce")
    cats = [c for c in CATS_BASE + ["REC_pheno"] if c in X.columns]
    for c in cats:
        X, Xte = _onehot(X, Xte, c)
    Xte = Xte.reindex(columns=X.columns, fill_value=0)
    info["n_cols"] = X.shape[1]
    info["cats"] = cats
    return X, y, Xte, info


Xd, y, Xted, INFO = build_design_v3(DATA, use_clinical=True, use_physio=True,
                                   use_ordinal=True, drop_qrs_pr=True)

print("design columns:", Xd.shape[1], "| train:", Xd.shape, "| test:", Xted.shape)
print("dropped constant:", len(INFO["dropped_const"]), "| dropped QRS/PR:", len(INFO["dropped_qrs_pr"]))
print("test STUDYTYPE counts:", test_raw["STUDYTYPE"].value_counts().to_dict())
Xd.head(3)


def make_folds(time, event, n_splits=5, seed=SEED):
    bins = pd.qcut(pd.Series(time), 4, labels=False, duplicates="drop")
    strata = pd.Series(event).astype(int).astype(str) + "_" + bins.astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(time)), strata))


COX_PARAMS = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.02, max_depth=2,
                  subsample=0.8965811504059262, colsample_bytree=0.08524391829150128,
                  min_child_weight=37.33995859275086, reg_lambda=0.8854827367761735,
                  tree_method="hist", seed=SEED)
AFT_PARAMS = dict(objective="survival:aft", eval_metric="aft-nloglik", eta=0.02, max_depth=2,
                  subsample=0.6224426926669111, colsample_bytree=0.055137310099129574,
                  min_child_weight=10.663363388032247, reg_lambda=0.43229351056121085,
                  tree_method="hist", seed=SEED)
N_ROUNDS_COX = 300
N_ROUNDS_AFT = 500

try:
    from catboost import CatBoostRegressor
    HAVE_CATBOOST = True
except Exception:
    HAVE_CATBOOST = False
print("catboost available:", HAVE_CATBOOST)


def xgb_cox_predict(Xtr, t, e, Xva):
    """XGBoost survival:cox — higher output = higher hazard."""
    d = xgb.DMatrix(Xtr, label=np.where(e == 1, t, -t), missing=np.nan)
    return xgb.train(COX_PARAMS, d, num_boost_round=N_ROUNDS_COX).predict(xgb.DMatrix(Xva, missing=np.nan))


def xgb_aft_predict(Xtr, t, e, Xva):
    """XGBoost survival:aft — risk = -predicted survival time."""
    d = xgb.DMatrix(Xtr, missing=np.nan)
    d.set_float_info("label_lower_bound", t.astype(float))
    d.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    return -xgb.train(AFT_PARAMS, d, num_boost_round=N_ROUNDS_AFT).predict(xgb.DMatrix(Xva, missing=np.nan))


def cat_surv_aft_predict(Xtr, t, e, Xva, iters=350):
    """CatBoost SurvivalAft with interval labels: [t, t] event, [t, -1] right-censored. Risk = -pred."""
    yy = np.column_stack([t, np.where(e == 1, t, -1.0)])
    m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=iters, depth=6,
                          learning_rate=0.03060690689861296, l2_leaf_reg=4.216916091989794,
                          random_seed=SEED, thread_count=-1, verbose=0)
    m.fit(Xtr, yy)
    return -m.predict(Xva)


def rsf_predict(Xtr, t, e, Xva):
    """Random Survival Forest (scikit-survival) — higher output = higher risk."""
    imp = SimpleImputer(strategy="median").fit(Xtr)
    m = RandomSurvivalForest(n_estimators=500, min_samples_leaf=35, max_features=0.1,
                             n_jobs=-1, random_state=SEED)
    m.fit(imp.transform(Xtr), Surv.from_arrays(e.astype(bool), t))
    return m.predict(imp.transform(Xva))


def coxnet_predict(Xtr, t, e, Xva):
    """Elastic-net Cox (scikit-survival); alpha selected by inner 3-fold CV."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    Xt = pre.fit_transform(Xtr)
    m = CoxnetSurvivalAnalysis(l1_ratio=0.11286610229411172, n_alphas=30,
                               alpha_min_ratio=0.09663877074437437, max_iter=100000)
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


def build_bio_features(base, data_dir, split):
    """Domain-invariant 'biological' features: protocol artifacts (schedule/recording counts,
    sparse MedDRA/ATC flags, QRS/PR) dropped; derived physiology, metastasis grouping, de-novo vs
    recurrent disease, disease-free interval, recency decays and dx-normalised prior-therapy timing
    added. Same builder for train and test (no target usage)."""
    tabs = {tt: pd.read_csv(data_dir / split / f"{tt}.csv", low_memory=False)
            for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
    b = base.set_index("USUBJID")
    ids = base["USUBJID"]
    F = pd.DataFrame(index=ids)
    F["age"] = b["AGEGROUP"].astype(float)
    F["age_young"] = (b["AGEGROUP"] <= 2).astype(float)
    F["age_old"] = (b["AGEGROUP"] >= 4).astype(float)
    F["premeno"] = (b["MENOSTAT"] == 1).astype(float)
    F["caucasian"] = (b["ETHNIC"] == 1).astype(float)
    F["stageinit"] = b["STAGEINIT"].astype(float)
    F["denovo"] = (b["STAGEINIT"] == 8).astype(float).where(b["STAGEINIT"].notna())
    F["recurrent"] = ((b["STAGEINIT"] < 8) & b["STAGEINIT"].notna()).astype(float)
    dx = (-b["STAGEINITDAY"]).clip(lower=0)
    F["dx_days"] = dx
    F["logdx"] = np.log1p(dx)
    F["meta"] = b["META"].astype(float)
    F["non_meta"] = (b["META"] == 0).astype(float)
    F["loc"] = b["LOC"].astype(float)
    ml = [f"METALOC{i}" for i in range(1, 7)]
    for i in range(1, 7):
        F[f"metaloc{i}"] = b[f"METALOC{i}"].astype(float)
    nmeta = b[ml].sum(axis=1, min_count=1)
    F["nmeta"] = nmeta
    F["liver_or_brain"] = ((b["METALOC4"] == 1) | (b["METALOC3"] == 1)).astype(float)
    F["bone_only"] = ((b["METALOC2"] == 1) & (nmeta == 1)).astype(float)
    F["liver_multi"] = ((b["METALOC4"] == 1) & (nmeta >= 2)).astype(float)
    F["visceral_cnt"] = b[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].sum(axis=1)
    for i in range(1, 4):
        F[f"rec{i}"] = b[f"RECSTATUS{i}"].astype(float)
    F["pr_neg"] = (b["RECSTATUS2"] == 0).astype(float).where(b["RECSTATUS2"].notna())
    grade = b["HISTGRAD"].where(b["HISTGRAD"] != 99)
    F["grade"] = grade
    F["high_grade"] = (grade >= 3).astype(float).where(grade.notna())
    F["rib1"] = (b["AEACNRIB"] == 1).astype(float)
    F["rib2"] = (b["AEACNRIB"] == 2).astype(float)
    for i in range(1, 5):
        F[f"ther{i}"] = b[f"THERAPY{i}"].astype(float)
    F["nther"] = b[[f"THERAPY{i}" for i in range(1, 6)]].sum(axis=1)
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        F[c.lower()] = b[c].astype(float)

    vs = tabs["VS"]
    if len(vs):
        h = vs.groupby("USUBJID")["HEIGHT"].median()
        vs = vs.copy()
        vs["BMI"] = vs["WEIGHT"] / (vs["USUBJID"].map(h) / 100.0) ** 2
        vs["PP"] = vs["SYSBP"] - vs["DIABP"]
        vs["MAP"] = vs["DIABP"] + (vs["SYSBP"] - vs["DIABP"]) / 3.0
        vs["SI"] = vs["HRTRATE"] / vs["SYSBP"].replace(0, np.nan)
        cols = ["HRTRATE", "SYSBP", "DIABP", "WEIGHT", "BMI", "PP", "MAP", "SI"]
        early = vs[vs["VSTESTDAY"] <= 14].groupby("USUBJID")[cols].median()
        late = vs[vs["VSTESTDAY"] >= 56].groupby("USUBJID")[cols].median()
        for c in cols:
            F[f"vs_{c}_base"] = early[c]
            F[f"vs_{c}_chg"] = late[c] - early[c]
        F["wpct_chg"] = 100 * (late["WEIGHT"] - early["WEIGHT"]) / early["WEIGHT"].replace(0, np.nan)

    ecog = tabs["ECOG"]
    if len(ecog):
        e0 = ecog[ecog["ECOGDAY"] <= 14].groupby("USUBJID")["ECOG"].median().reindex(F.index)
        e1 = ecog[ecog["ECOGDAY"] >= 56].groupby("USUBJID")["ECOG"].median().reindex(F.index)
        F["ecog_base"] = e0
        F["ecog_max"] = ecog.groupby("USUBJID")["ECOG"].max().reindex(F.index)
        F["ecog_worse"] = (e1 > e0).astype(float).where(e1.notna() & e0.notna())

    for qtab, qcols in [("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"])]:
        q = tabs[qtab]
        if len(q):
            q0 = q[q["QSDAY"] <= 14].groupby("USUBJID")[qcols].median()
            q1 = q[q["QSDAY"] >= 56].groupby("USUBJID")[qcols].median()
            for c in qcols:
                F[f"q{c}_base"] = q0[c]
                F[f"q{c}_chg"] = q1[c] - q0[c]

    ecg = tabs["ECG"]
    if len(ecg):
        ecg = ecg.copy()
        ecg["QTCF"] = ecg["QTCFTIME"].clip(300, 650)
        ecg["RR"] = ecg["RRINTERV"].clip(300, 1600)
        g0 = ecg[ecg["ECGDAY"] <= 14].groupby("USUBJID")[["QTCF", "RR", "EGHEARTRAT"]].median()
        g1 = ecg[ecg["ECGDAY"] >= 56].groupby("USUBJID")[["QTCF", "RR", "EGHEARTRAT"]].median()
        for c in ["QTCF", "RR", "EGHEARTRAT"]:
            F[f"ecg_{c}_base"] = g0[c]
            F[f"ecg_{c}_chg"] = g1[c] - g0[c]
        F["qtcat_max"] = ecg.groupby("USUBJID")["QTINTERCAT"].max()

    m = tabs["PriorMED"]
    if len(m):
        g = m.groupby("USUBJID")
        F["pm_n"] = g.size()
        F["pm_nclass"] = g["PTMEDNAM"].nunique()
        for k in range(1, 7):
            F[f"pm_cls{k}"] = (m["PTMEDNAM"] == k).groupby(m["USUBJID"]).sum()
        for k in (1, 2, 3):
            F[f"pm_set{k}"] = (m["PTMEDSET"] == k).groupby(m["USUBJID"]).sum()
        F["pm_prog"] = (m["PTMEDREAS"] == 1).groupby(m["USUBJID"]).sum()
        F["pm_pd"] = (m["PTMEDBRESP"] == 4).groupby(m["USUBJID"]).sum()
        F["pm_best_resp"] = g["PTMEDBRESP"].min()
        F["pm_first_start"] = g["PTMEDSTARTDAY"].min()
        F["pm_last_end"] = g["PTMEDENDDAY"].max()
        F["pm_last_start"] = g["PTMEDSTARTDAY"].max()
        F["pm_log_first"] = np.log1p((-F["pm_first_start"]).clip(lower=0))
        F["pm_log_last"] = np.log1p((-F["pm_last_end"]).clip(lower=0))
        F["pm_end_rec365"] = 1 / (1 + np.clip((-F["pm_last_end"]).fillna(1e6), 0, None) / 365.0)
        F["pm_start_rec730"] = 1 / (1 + np.clip((-F["pm_last_start"]).fillna(1e6), 0, None) / 730.0)
        F["pm_ongoing"] = (m["PTMEDENDDAY"].isna() | (m["PTMEDENDDAY"] > 0)).groupby(m["USUBJID"]).sum()
    r = tabs["PriorRAD"]
    if len(r):
        F["rad_n"] = r.groupby("USUBJID").size()
        F["rad_last_end"] = r.groupby("USUBJID")["RADIOENDDAY"].max()
        for k in range(1, 7):
            F[f"rad_loc{k}"] = (r["RADIOLOC"] == k).groupby(r["USUBJID"]).sum()
    s = tabs["PriorSUR"]
    if len(s):
        F["sur_n"] = s.groupby("USUBJID").size()
        F["sur_first"] = s.groupby("USUBJID")["SURGERYDAY"].min()
        F["sur_resid"] = (s["SURGERYRESIDIS"] == 1).groupby(s["USUBJID"]).sum()

    for c in F.columns:
        if c.startswith(("pm_n", "pm_cls", "pm_set", "pm_prog", "pm_pd", "pm_ongoing",
                         "rad_n", "rad_loc", "sur_n", "sur_resid")):
            F[c] = F[c].fillna(0.0)
    F["pm_first_over_dx"] = F["pm_log_first"] / F["logdx"].replace(0, np.nan)
    F["pm_last_over_dx"] = F["pm_log_last"] / F["logdx"].replace(0, np.nan)
    return F.astype(float)


from scipy.optimize import minimize
from scipy.special import expit


def prep_fit(X):
    X = X.astype(float)
    med = X.median().fillna(0)
    miss = [c for c in X.columns if X[c].isna().mean() > 0.05]
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    Z = X.fillna(med).clip(lo, hi, axis=1)
    Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")], axis=1)
    mu, sd = Z.mean(), Z.std().replace(0, 1).fillna(1)
    return {"med": med, "miss": miss, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "cols": list(X.columns)}


def prep_apply(st, X):
    X = X[st["cols"]].astype(float)
    Z = X.fillna(st["med"]).clip(st["lo"], st["hi"], axis=1)
    Z = pd.concat([Z, X[st["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)
    return ((Z - st["mu"]) / st["sd"]).fillna(0).values


def pair_logit_predict(Xtr, Ttr, Etr, Xva, l2=1.5, max_pairs=400000, seed=SEED):
    """Linear ranker on comparable event pairs (direct Harrell-C surrogate)."""
    st = prep_fit(pd.DataFrame(Xtr))
    z = prep_apply(st, pd.DataFrame(Xtr))
    t = np.asarray(Ttr, float)
    e = np.asarray(Etr, int)
    ok = ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))) & (e[:, None] == 1)
    i, j = np.where(ok)
    if len(i) > max_pairs:
        s = np.random.default_rng(seed).choice(len(i), max_pairs, replace=False)
        i, j = i[s], j[s]
    n = len(t)

    def obj(w):
        s = z @ w
        dlt = s[j] - s[i]
        g = expit(dlt) / len(i)
        grad = np.bincount(j, g, n) - np.bincount(i, g, n)
        return float(np.logaddexp(0, dlt).mean() + 0.5 * l2 * (w @ w)), z.T @ grad + l2 * w

    w = minimize(obj, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
    return prep_apply(st, pd.DataFrame(Xva)) @ w


# ===== leader's compact-clinical head (Compact_IPCW_P) — bundled modules =====
import sys as _sys, tempfile as _tf
from pathlib import Path as _P
CH_MODULES = {'common.py': 'import numpy as np\nimport pandas as pd\n\ndef rank01(x):\n    return pd.Series(np.asarray(x, float)).rank(method="average").values / max(len(x), 1)\n', 'features.py': 'import warnings; warnings.filterwarnings("ignore")\n"""Patient-level feature builder. One row per patient, indexed by USUBJID (same order as base)."""\nimport numpy as np\nimport pandas as pd\n\nDAYCOL = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}\nLONG_VARS = {\n    "VS": ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI", "PP"],\n    "ECOG": ["ECOG"],\n    "ECG": ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"],\n    "QS1": ["SCORE1", "SCORE2", "SCORE3"],\n    "QS2": ["SCORE4", "SCORE5"],\n}\nSPARSE_PREFIX = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")\nCOUNT_BLOCKS = ["SAESOC", "SAEHLG", "CTCSOC", "CTCHLG", "MHSOC", "MHHLG", "CMATC"]\n\n\ndef _long_summary(df, dcol, vcols, prefix, ids):\n    out = pd.DataFrame(index=ids)\n    df = df.dropna(subset=[dcol])\n    df = df[df[dcol] >= -365]\n    # patient-day median\n    vcols = [v for v in vcols if v in df.columns]\n    d0 = df.groupby(["USUBJID", dcol])[vcols].median().reset_index().sort_values(["USUBJID", dcol])\n    for v in vcols:\n        d = d0[["USUBJID", dcol, v]].dropna()\n        if d.empty:\n            continue\n        g = d.groupby("USUBJID")[v]\n        x = d[dcol].astype(float)\n        y = d[v].astype(float)\n        s = pd.DataFrame({"USUBJID": d.USUBJID, "x": x, "y": y, "xx": x * x, "xy": x * y})\n        S = s.groupby("USUBJID").agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum"))\n        den = S.n * S.sxx - S.sx ** 2\n        slope = (S.n * S.sxy - S.sx * S.sy) / den.where(den > 1e-9)\n        early = d[d[dcol] <= 14].copy()\n        early["k"] = early[dcol].abs()\n        base = early.sort_values(["USUBJID", "k"]).groupby("USUBJID")[v].first()\n        late = d[d[dcol] > 14].groupby("USUBJID")[v].last()\n        late56 = d[d[dcol] >= 56].groupby("USUBJID")[v].last()\n        r = pd.DataFrame({\n            f"{prefix}{v}_first": g.first(), f"{prefix}{v}_last": g.last(),\n            f"{prefix}{v}_min": g.min(), f"{prefix}{v}_max": g.max(),\n            f"{prefix}{v}_mean": g.mean(), f"{prefix}{v}_slope": slope * 30.0,\n        })\n        r[f"{prefix}{v}_base"] = base\n        r[f"{prefix}{v}_late"] = late\n        r[f"{prefix}{v}_late56"] = late56\n        r[f"{prefix}{v}_chg"] = late - base\n        out = out.join(r)\n    return out\n\n\ndef build_features(base, tabs):\n    ids = base.USUBJID.values\n    b = base.set_index("USUBJID")\n    F = pd.DataFrame(index=ids)\n\n    # ---------------- patient table ----------------\n    F["p_age"] = b.AGEGROUP\n    F["p_meno"] = b.MENOSTAT\n    F["p_premeno"] = (b.MENOSTAT == 1).astype(float)\n    for code in (1, 2, 3, 97, 98):\n        F[f"p_eth{code}"] = (b.ETHNIC == code).astype(float)\n    F["p_stageinit"] = b.STAGEINIT\n    F["p_stageinit_na"] = b.STAGEINIT.isna().astype(float)\n    F["p_denovo"] = (b.STAGEINIT == 8).astype(float)\n    F["p_early_stage"] = b.STAGEINIT.between(0, 4).astype(float)\n    F["p_stage3"] = b.STAGEINIT.between(5, 7).astype(float)\n    F["p_stagebsl"] = b.STAGEBSL\n    F["p_stagebsl4"] = (b.STAGEBSL == 8).astype(float)\n    dx = (-b.STAGEINITDAY).clip(lower=0)\n    F["p_dx_days"] = dx\n    F["p_logdx"] = np.log1p(dx)\n    # disease-free interval proxy: recurrent patients with long time since diagnosis\n    F["p_recur_dx"] = np.where(b.STAGEINIT == 8, 0.0, np.log1p(dx))\n    F["p_dx_lt1y"] = (dx < 365).astype(float).where(dx.notna())\n    F["p_dx_lt2y"] = (dx < 730).astype(float).where(dx.notna())\n    F["p_meta"] = b.META\n    F["p_loc"] = b.LOC\n    ml = b[[f"METALOC{k}" for k in range(1, 7)]]\n    for k in range(1, 7):\n        F[f"p_metaloc{k}"] = b[f"METALOC{k}"]\n    F["p_nmeta"] = ml.sum(axis=1, min_count=1)\n    F["p_nmeta_na"] = ml.isna().all(axis=1).astype(float)\n    for k in range(1, 4):\n        F[f"p_rec{k}"] = b[f"RECSTATUS{k}"]\n    F["p_grade"] = b.HISTGRAD.where(b.HISTGRAD.between(1, 4))\n    F["p_grade3"] = (b.HISTGRAD >= 3).astype(float).where(b.HISTGRAD.between(1, 4))\n    F["p_ae_rib1"] = (b.AEACNRIB == 1).astype(float)\n    F["p_ae_rib2"] = (b.AEACNRIB == 2).astype(float)\n    F["p_ae_rib_any"] = b.AEACNRIB.notna().astype(float)\n    for k in range(1, 6):\n        F[f"p_ther{k}"] = b[f"THERAPY{k}"]\n    F["p_nther"] = b[[f"THERAPY{k}" for k in range(1, 6)]].sum(axis=1)\n    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):\n        F[f"c_{c}"] = b[c]\n    for block in COUNT_BLOCKS:\n        cols = [c for c in b.columns if c.startswith(block + "_")]\n        cnt = b[cols].fillna(0)\n        F[f"c_{block}_distinct"] = (cnt > 0).sum(axis=1)\n    sparse = [c for c in b.columns if c.startswith(SPARSE_PREFIX)]\n    S = b[sparse].fillna(0)\n    S.columns = ["sp_" + c for c in sparse]\n    F = F.join(S)\n\n    # ---------------- longitudinal ----------------\n    vs = tabs["VS"].copy()\n    if len(vs):\n        h = vs.HEIGHT.where(vs.HEIGHT.between(130, 210)).groupby(vs.USUBJID).median()\n        vs["BMI"] = vs.WEIGHT / (vs.USUBJID.map(h) / 100.0) ** 2\n        vs["PP"] = vs.SYSBP - vs.DIABP\n    pre = {"VS": "v_", "ECOG": "e_", "ECG": "g_", "QS1": "q_", "QS2": "q_"}\n    for t, vars_ in LONG_VARS.items():\n        df = vs if t == "VS" else tabs[t].copy()\n        if t == "ECG" and len(df):\n            df["QTCFTIME"] = df.QTCFTIME.clip(300, 650)\n            df["RRINTERV"] = df.RRINTERV.clip(300, 1600)\n        if len(df):\n            F = F.join(_long_summary(df, DAYCOL[t], vars_, pre[t], ids))\n            dd = df.dropna(subset=[DAYCOL[t]])\n            F[f"n_{t}"] = dd.groupby("USUBJID").size().reindex(ids).fillna(0).values\n            F[f"n_{t}_days"] = dd.groupby("USUBJID")[DAYCOL[t]].nunique().reindex(ids).fillna(0).values\n            F[f"n_{t}_fu"] = dd[dd[DAYCOL[t]] > 14].groupby("USUBJID")[DAYCOL[t]].nunique().reindex(ids).fillna(0).values\n            F[f"n_{t}_lastday"] = dd.groupby("USUBJID")[DAYCOL[t]].max().reindex(ids).values\n        else:\n            F[f"n_{t}"] = 0.0\n            F[f"n_{t}_days"] = 0.0\n            F[f"n_{t}_fu"] = 0.0\n            F[f"n_{t}_lastday"] = np.nan\n    if "v_WEIGHT_base" in F:\n        F["v_wpct"] = 100 * (F.v_WEIGHT_late - F.v_WEIGHT_base) / F.v_WEIGHT_base\n        F["v_wpct_all"] = 100 * (F.v_WEIGHT_last - F.v_WEIGHT_first) / F.v_WEIGHT_first\n    if "e_ECOG_max" in F:\n        F["e_worse"] = (F.e_ECOG_last > F.e_ECOG_first).astype(float).where(F.e_ECOG_last.notna())\n        F["e_ge1_base"] = (F.e_ECOG_base >= 1).astype(float).where(F.e_ECOG_base.notna())\n        F["e_ge2_max"] = (F.e_ECOG_max >= 2).astype(float).where(F.e_ECOG_max.notna())\n    ecg = tabs["ECG"]\n    if len(ecg):\n        F["g_qtcat_max"] = ecg.groupby("USUBJID").QTINTERCAT.max().reindex(ids).values\n        F["g_qtcf_gt480"] = (ecg.QTCFTIME > 480).groupby(ecg.USUBJID).sum().reindex(ids).values\n\n    # ---------------- prior systemic therapy ----------------\n    m = tabs["PriorMED"].copy()\n    if len(m):\n        g = m.groupby("USUBJID")\n        F["m_n"] = g.size()\n        F["m_nclass"] = g.PTMEDNAM.nunique()\n        for k in range(1, 7):\n            F[f"m_cls{k}"] = (m.PTMEDNAM == k).groupby(m.USUBJID).sum()\n        for k in (1, 2, 3):\n            F[f"m_set{k}"] = (m.PTMEDSET == k).groupby(m.USUBJID).sum()\n        F["m_setna"] = m.PTMEDSET.isna().groupby(m.USUBJID).sum()\n        F["m_reas_prog"] = (m.PTMEDREAS == 1).groupby(m.USUBJID).sum()\n        F["m_reas_other"] = (m.PTMEDREAS == 2).groupby(m.USUBJID).sum()\n        for k in (1, 2, 3, 4):\n            F[f"m_resp{k}"] = (m.PTMEDBRESP == k).groupby(m.USUBJID).sum()\n        F["m_resp_best"] = g.PTMEDBRESP.min()\n        F["m_resp_worst"] = g.PTMEDBRESP.max()\n        F["m_last_end"] = np.log1p((-g.PTMEDENDDAY.max()).clip(lower=0))\n        F["m_first_start"] = np.log1p((-g.PTMEDSTARTDAY.min()).clip(lower=0))\n        F["m_last_start"] = np.log1p((-g.PTMEDSTARTDAY.max()).clip(lower=0))\n        F["m_ongoing"] = (m.PTMEDENDDAY.isna() | (m.PTMEDENDDAY > 0)).groupby(m.USUBJID).sum()\n        dur = (m.PTMEDENDDAY - m.PTMEDSTARTDAY)\n        F["m_dur_max"] = np.log1p(dur.clip(lower=0).groupby(m.USUBJID).max())\n        F["m_dur_sum"] = np.log1p(dur.clip(lower=0).groupby(m.USUBJID).sum())\n        # recent therapy ended < 1y / 2y before baseline (relapse on/after adjuvant)\n        F["m_end_lt1y"] = (m.PTMEDENDDAY > -365).groupby(m.USUBJID).sum()\n        F["m_end_lt2y"] = (m.PTMEDENDDAY > -730).groupby(m.USUBJID).sum()\n        # adjuvant endocrine-like (class != 5) ended recently -> endocrine resistance proxy\n        adj = m[(m.PTMEDSET == 1)]\n        F["m_adj_last_end"] = np.log1p((-adj.groupby("USUBJID").PTMEDENDDAY.max()).clip(lower=0))\n        for k in (1, 2, 3, 4, 5):\n            mk = m[m.PTMEDNAM == k]\n            F[f"m_cls{k}_last_end"] = np.log1p((-mk.groupby("USUBJID").PTMEDENDDAY.max()).clip(lower=0))\n        F["m_prog_recent"] = ((m.PTMEDREAS == 1) & (m.PTMEDENDDAY > -730)).groupby(m.USUBJID).sum()\n        F["m_adv"] = ((m.PTMEDSET == 3) | (m.PTMEDREAS == 1)).groupby(m.USUBJID).sum()\n    r = tabs["PriorRAD"]\n    if len(r):\n        g = r.groupby("USUBJID")\n        F["r_n"] = g.size()\n        F["r_last_end"] = np.log1p((-g.RADIOENDDAY.max()).clip(lower=0))\n        F["r_first_start"] = np.log1p((-g.RADIOSTARTDAY.min()).clip(lower=0))\n        for k in range(1, 7):\n            F[f"r_loc{k}"] = (r.RADIOLOC == k).groupby(r.USUBJID).sum()\n        for k in (1, 2, 3):\n            F[f"r_set{k}"] = (r.RADIOSET == k).groupby(r.USUBJID).sum()\n        F["r_recent"] = (r.RADIOSTARTDAY > -365).groupby(r.USUBJID).sum()\n    s = tabs["PriorSUR"]\n    if len(s):\n        g = s.groupby("USUBJID")\n        F["s_n"] = g.size()\n        F["s_last"] = np.log1p((-g.SURGERYDAY.max()).clip(lower=0))\n        F["s_first"] = np.log1p((-g.SURGERYDAY.min()).clip(lower=0))\n        F["s_resid"] = (s.SURGERYRESIDIS == 1).groupby(s.USUBJID).sum()\n        F["s_resid0"] = (s.SURGERYRESIDIS == 0).groupby(s.USUBJID).sum()\n        F["s_resid_na"] = (s.SURGERYRESIDIS >= 98).groupby(s.USUBJID).sum()\n        F["s_recent"] = (s.SURGERYDAY > -365).groupby(s.USUBJID).sum()\n    zero_fill = [c for c in F.columns if c.startswith(("m_n", "m_ncl", "m_cls", "m_set", "m_reas", "m_resp1", "m_resp2",\n                                                       "m_resp3", "m_resp4", "m_ongoing", "m_end_lt", "m_prog", "m_adv",\n                                                       "r_n", "r_loc", "r_set", "r_recent", "s_n", "s_resid", "s_recent"))\n                 and not c.endswith("_last_end")]\n    for c in zero_fill:\n        F[c] = F[c].fillna(0)\n    for c in ("m_n", "r_n", "s_n"):\n        if c not in F:\n            F[c] = 0.0\n    F["n_prior_any"] = F["m_n"] + F["r_n"] + F["s_n"]\n    F["has_prior_med"] = (F["m_n"] > 0).astype(float)\n    F["has_prior_rad"] = (F["r_n"] > 0).astype(float)\n    F["has_prior_sur"] = (F["s_n"] > 0).astype(float)\n\n    # ---------------- recency encodings (0 = never / long ago, 1 = at baseline) ----------------\n    def rec(series, scale):\n        yrs = (-series).clip(lower=0) / 365.25\n        return np.exp(-yrs / scale).reindex(ids).fillna(0.0).values\n\n    m = tabs["PriorMED"]\n    r = tabs["PriorRAD"]\n    s = tabs["PriorSUR"]\n    for sc in (1.0, 3.0):\n        tag = f"{int(sc)}"\n        if len(m):\n            g = m.groupby("USUBJID")\n            F[f"x_med_end_r{tag}"] = rec(g.PTMEDENDDAY.max().fillna(g.PTMEDSTARTDAY.max()), sc)\n            F[f"x_med_start_r{tag}"] = rec(g.PTMEDSTARTDAY.max(), sc)\n            F[f"x_med_first_r{tag}"] = rec(g.PTMEDSTARTDAY.min(), sc)\n            for k in (2, 4, 5):\n                mk = m[m.PTMEDNAM == k]\n                F[f"x_cls{k}_end_r{tag}"] = rec(mk.groupby("USUBJID").PTMEDENDDAY.max(), sc)\n            adj = m[m.PTMEDSET == 1]\n            F[f"x_adj_end_r{tag}"] = rec(adj.groupby("USUBJID").PTMEDENDDAY.max(), sc)\n            pg = m[m.PTMEDREAS == 1]\n            F[f"x_prog_end_r{tag}"] = rec(pg.groupby("USUBJID").PTMEDENDDAY.max(), sc)\n        if len(r):\n            F[f"x_rad_end_r{tag}"] = rec(r.groupby("USUBJID").RADIOENDDAY.max(), sc)\n        if len(s):\n            F[f"x_sur_r{tag}"] = rec(s.groupby("USUBJID").SURGERYDAY.max(), sc)\n        # diagnosis recency only for recurrent (non de novo) patients\n        dxr = pd.Series(b.STAGEINITDAY.values, index=ids).where(b.STAGEINIT.values != 8)\n        F[f"x_dx_recur_r{tag}"] = rec(dxr, sc)\n    # any prior event (therapy/rad/surgery) most recent\n    allev = []\n    if len(m):\n        allev.append(m[["USUBJID"]].assign(d=m.PTMEDENDDAY.fillna(m.PTMEDSTARTDAY)))\n    if len(r):\n        allev.append(r[["USUBJID"]].assign(d=r.RADIOENDDAY.fillna(r.RADIOSTARTDAY)))\n    if len(s):\n        allev.append(s[["USUBJID"]].assign(d=s.SURGERYDAY))\n    if allev:\n        a = pd.concat(allev).groupby("USUBJID").d.max()\n        F["x_any_r1"] = rec(a, 1.0)\n        F["x_any_r3"] = rec(a, 3.0)\n        F["x_any_yrs"] = ((-a).clip(lower=0) / 365.25).reindex(ids).values\n\n    # ---------------- line-of-therapy flags (pretreated / endocrine-resistant proxies) ----------------\n    def flag(rows):\n        if not len(m):\n            return np.zeros(len(ids))\n        return pd.Series(ids).isin(m.loc[rows, "USUBJID"]).values.astype(float)\n    if len(m):\n        F["b_recent_or_ongoing"] = flag((m.PTMEDENDDAY > -365) | m.PTMEDENDDAY.isna())\n        F["b_recent_6m"] = flag((m.PTMEDENDDAY > -183) | m.PTMEDENDDAY.isna())\n        F["b_prog_1y"] = flag((m.PTMEDREAS == 1) & (m.PTMEDENDDAY > -365))\n        F["b_adv"] = flag(m.PTMEDSET == 3)\n        F["b_adv_or_prog"] = np.maximum(F["b_adv"].values, F["b_prog_1y"].values)\n    else:\n        for c in ("b_recent_or_ongoing", "b_recent_6m", "b_prog_1y", "b_adv", "b_adv_or_prog"):\n            F[c] = 0.0\n    return F.astype(float)\n\n\ndef groups(cols):\n    return {\n        "sched": [c for c in cols if c.startswith("n_")],\n        "count": [c for c in cols if c.startswith("c_")],\n        "sparse": [c for c in cols if c.startswith("sp_")],\n        "long": [c for c in cols if c[:2] in ("v_", "e_", "g_", "q_")],\n        "prior": [c for c in cols if c[:2] in ("m_", "r_", "s_", "x_", "b_")] + [c for c in cols if c.startswith("has_prior")],\n        "patient": [c for c in cols if c.startswith("p_")],\n    }\n\n\ndef usable(F, min_minor=10):\n    keep = []\n    for c in F.columns:\n        x = F[c]\n        if x.nunique(dropna=True) <= 1:\n            continue\n        xf = x.fillna(-999)\n        if (xf != xf.mode().iloc[0]).sum() < min_minor:\n            continue\n        keep.append(c)\n    return keep\n', 'k1.py': 'K1 = ["p_age", "p_premeno", "p_denovo", "p_stageinit_na", "p_logdx", "p_meta", "p_loc"] + [f"p_metaloc{k}" for k in range(1, 7)] + \\\n     ["p_nmeta", "p_rec1", "p_rec2", "p_rec3", "p_grade", "p_ther1", "p_ther3",\n      "m_n", "m_reas_prog", "m_resp4", "m_set3", "x_med_end_r1", "x_med_start_r1", "x_med_first_r1", "x_rad_end_r1", "x_sur_r1",\n      "x_dx_recur_r1", "x_prog_end_r1", "x_adj_end_r1", "x_cls5_end_r1", "e_ECOG_base", "e_ECOG_last", "e_ECOG_max"]\nH7 = (180, 250, 350, 450, 600, 800, 1100)\nB = ["b_recent_or_ongoing", "b_recent_6m", "b_prog_1y", "b_adv", "b_adv_or_prog"]\nK2 = K1 + B\nMEAS = ["v_PP_mean", "v_SYSBP_mean", "v_HRTRATE_mean", "v_BMI_mean", "v_wpct", "g_RRINTERV_mean", "g_QTCFTIME_mean",\n        "g_QTINTERV_chg", "q_SCORE1_mean", "q_SCORE2_mean", "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_mean", "e_ECOG_mean"]\nMEAS_S = ["v_PP_mean", "v_HRTRATE_mean", "v_wpct", "g_RRINTERV_mean", "q_SCORE1_mean", "q_SCORE2_mean", "q_SCORE5_mean"]\n', 'pub_models.py': '"""Survival rankers: fit(X, T, E) / predict(X) -> higher = earlier progression."""\nimport numpy as np\nimport pandas as pd\nfrom scipy.optimize import minimize\nfrom common import rank01\nfrom threadpoolctl import threadpool_limits\n\ndef prep_fit(X, clip=True, miss_flags=True):\n    X = X.astype(float)\n    med = X.median().fillna(0)\n    miss = [c for c in X.columns if X[c].isna().mean() > 0.05] if miss_flags else []\n    lo, hi = X.quantile(0.01), X.quantile(0.99)\n    Z = X.fillna(med)\n    if clip:\n        Z = Z.clip(lo, hi, axis=1)\n    Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")], axis=1)\n    mu, sd = Z.mean(), Z.std().replace(0, 1).fillna(1)\n    return {"med": med, "miss": miss, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "clip": clip, "cols": list(X.columns)}\n\n\ndef prep_apply(st, X):\n    X = X[st["cols"]].astype(float)\n    Z = X.fillna(st["med"])\n    if st["clip"]:\n        Z = Z.clip(st["lo"], st["hi"], axis=1)\n    Z = pd.concat([Z, X[st["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)\n    return ((Z - st["mu"]) / st["sd"]).fillna(0).values\n\n\ndef cox_obj(beta, Z, T, E, l2, l1=0.0):\n    """Breslow NLL / n_events + ridge. Rows sorted by time desc."""\n    eta = Z @ beta\n    sh = eta.max()\n    w = np.exp(eta - sh)\n    S0 = np.cumsum(w)\n    S1 = np.cumsum(w[:, None] * Z, axis=0)\n    last = np.searchsorted(-T, -T, side="right") - 1\n    S0t, S1t = S0[last], S1[last]\n    ev = E == 1\n    ll = np.sum(eta[ev] - np.log(S0t[ev]) - sh)\n    grad = Z[ev].sum(0) - (S1t[ev] / S0t[ev, None]).sum(0)\n    n = max(ev.sum(), 1)\n    return -ll / n + 0.5 * l2 * beta @ beta, -grad / n + l2 * beta\n\n\nclass CoxRidge:\n    def __init__(self, l2=0.1, cols=None, clip=True):\n        self.l2, self.cols, self.clip = l2, cols, clip\n\n    def fit(self, X, T, E):\n        X = X[self.cols] if self.cols is not None else X\n        self.st = prep_fit(X, clip=self.clip)\n        Z = prep_apply(self.st, X)\n        o = np.argsort(-np.asarray(T), kind="stable")\n        Z, T, E = Z[o], np.asarray(T, float)[o], np.asarray(E, float)[o]\n        with threadpool_limits(limits=1, user_api="blas"):\n            r = minimize(cox_obj, np.zeros(Z.shape[1]), args=(Z, T, E, self.l2), jac=True, method="L-BFGS-B",\n                         options={"maxiter": 1000})\n        self.beta = r.x\n        return self\n\n    def predict(self, X):\n        X = X[self.cols] if self.cols is not None else X\n        return prep_apply(self.st, X) @ self.beta\n\n\nclass XGBCox:\n    def __init__(self, cols=None, rounds=400, seed=0, **kw):\n        self.cols = cols\n        self.kw = dict(objective="survival:cox", eta=0.02, max_depth=2, subsample=0.8, colsample_bynode=0.5,\n                       min_child_weight=5, reg_lambda=5.0, nthread=4, verbosity=0, seed=seed)\n        self.kw.update(kw)\n        self.rounds = rounds\n\n    def fit(self, X, T, E):\n        import xgboost as xgb\n        X = X[self.cols] if self.cols is not None else X\n        self.c = list(X.columns)\n        y = np.where(np.asarray(E) == 1, np.asarray(T, float), -np.asarray(T, float))\n        self.m = xgb.train(self.kw, xgb.DMatrix(X.values.astype(float), label=y), self.rounds)\n        return self\n\n    def predict(self, X):\n        import xgboost as xgb\n        return self.m.predict(xgb.DMatrix(X[self.c].values.astype(float)), output_margin=True)\n\n\ndef martingale_target(T, E):\n    T = np.asarray(T, float)\n    E = np.asarray(E, float)\n    ut, inv = np.unique(T, return_inverse=True)\n    d = np.bincount(inv, weights=E)\n    cnt = np.bincount(inv)\n    nrisk = np.cumsum(cnt[::-1])[::-1]\n    H = np.cumsum(d / nrisk)\n    return E - H[inv]\n\n\nclass ETMart:\n    def __init__(self, cols=None, n=500, leaf=20, mf=0.3, seed=0, kind="et", depth=None):\n        self.cols, self.n, self.leaf, self.mf, self.seed, self.kind, self.depth = cols, n, leaf, mf, seed, kind, depth\n\n    def fit(self, X, T, E):\n        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor\n        X = X[self.cols] if self.cols is not None else X\n        self.st = prep_fit(X, clip=False)\n        M = ExtraTreesRegressor if self.kind == "et" else RandomForestRegressor\n        self.m = M(n_estimators=self.n, min_samples_leaf=self.leaf, max_features=self.mf, n_jobs=4,\n                   max_depth=self.depth, random_state=self.seed).fit(prep_apply(self.st, X), martingale_target(T, E))\n        return self\n\n    def predict(self, X):\n        return self.m.predict(prep_apply(self.st, X))\n\n\ndef censor_survival(duration, observed, query):\n    times, inverse, counts = np.unique(duration, return_inverse=True, return_counts=True)\n    at_risk = np.cumsum(counts[::-1])[::-1]\n    censored = np.bincount(inverse, weights=~np.asarray(observed, bool))\n    surv_after = np.r_[1.0, np.cumprod(1.0 - censored / at_risk)]\n    return surv_after[np.searchsorted(times, query, side="left")]\n\n\nclass Horizons:\n    """IPCW-weighted classifiers at several horizons (days after landmark 99)."""\n    def __init__(self, cols=None, horizons=(250, 400, 640), kind="cat", seed=0, iters=250, depth=4, lr=0.035, l2=12):\n        self.cols, self.h, self.kind, self.seed = cols, horizons, kind, seed\n        self.iters, self.depth, self.lr, self.l2 = iters, depth, lr, l2\n\n    def fit(self, X, T, E):\n        X = X[self.cols] if self.cols is not None else X\n        self.c = list(X.columns)\n        T = np.asarray(T, float)\n        E = np.asarray(E, bool)\n        self.ms = []\n        Xv = X.values.astype(float)\n        if self.kind != "cat":\n            self.med = np.nanmedian(Xv, axis=0)\n            self.med = np.where(np.isnan(self.med), 0, self.med)\n            Xv = np.where(np.isnan(Xv), self.med, Xv)\n        for h in self.h:\n            prog = E & (T < h)\n            sel = prog | (T >= h)\n            w = 1.0 / censor_survival(T, E, np.minimum(T[sel], h)).clip(min=0.2)\n            if self.kind == "cat":\n                from catboost import CatBoostClassifier\n                m = CatBoostClassifier(iterations=self.iters, depth=self.depth, learning_rate=self.lr,\n                                       l2_leaf_reg=self.l2, random_seed=self.seed, verbose=False,\n                                       thread_count=4, allow_writing_files=False)\n            else:\n                from sklearn.ensemble import ExtraTreesClassifier\n                m = ExtraTreesClassifier(n_estimators=300, max_depth=7, min_samples_leaf=9, max_features=0.5,\n                                         random_state=self.seed, n_jobs=4)\n            m.fit(Xv[sel], prog[sel], sample_weight=w)\n            self.ms.append(m)\n        return self\n\n    def predict(self, X):\n        Xv = X[self.c].values.astype(float)\n        if self.kind != "cat":\n            Xv = np.where(np.isnan(Xv), self.med, Xv)\n        return np.mean([m.predict_proba(Xv)[:, 1] for m in self.ms], axis=0)\n\n\nclass Bag:\n    """Average ranks of the same model over several seeds."""\n    def __init__(self, mk, seeds=(0, 1, 2)):\n        self.mk, self.seeds = mk, seeds\n\n    def fit(self, X, T, E):\n        self.ms = [self.mk(s).fit(X, T, E) for s in self.seeds]\n        return self\n\n    def predict(self, X):\n                return np.mean([rank01(m.predict(X)) for m in self.ms], axis=0)\n\n\nclass PairLogit:\n    """Linear ranker trained on comparable pairs with a logistic loss (direct C-index surrogate)."""\n    def __init__(self, cols=None, l2=1.5, max_pairs=400000, seed=0):\n        self.cols, self.l2, self.max_pairs, self.seed = cols, l2, max_pairs, seed\n\n    def fit(self, X, T, E):\n        from scipy.special import expit\n        X = X[self.cols] if self.cols is not None else X\n        self.st = prep_fit(X)\n        z = prep_apply(self.st, X)\n        t = np.asarray(T, float)\n        e = np.asarray(E, int)\n        ok = ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))) & (e[:, None] == 1)\n        i, j = np.where(ok)\n        if len(i) > self.max_pairs:\n            rng = np.random.default_rng(self.seed)\n            s = rng.choice(len(i), self.max_pairs, replace=False)\n            i, j = i[s], j[s]\n        n = len(t)\n        l2 = self.l2\n\n        def obj(w):\n            s = z @ w\n            dlt = s[j] - s[i]\n            g = expit(dlt) / len(i)\n            grad = np.bincount(j, g, n) - np.bincount(i, g, n)\n            return np.logaddexp(0, dlt).mean() + 0.5 * l2 * (w @ w), z.T @ grad + l2 * w\n        with threadpool_limits(limits=1, user_api="blas"):\n            self.w = minimize(obj, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x\n        return self\n\n    def predict(self, X):\n        return prep_apply(self.st, X) @ self.w\n\n\nclass Imputed:\n    """Wrap a model: median-impute NaNs (train medians) for given columns so missingness carries no signal."""\n    def __init__(self, inner, cols):\n        self.inner, self.cols = inner, cols\n\n    def fit(self, X, T, E):\n        X = X[self.cols].astype(float)\n        self.med = X.median().fillna(0)\n        self.inner.fit(X.fillna(self.med), T, E)\n        return self\n\n    def predict(self, X):\n        return self.inner.predict(X[self.cols].astype(float).fillna(self.med))\n', 'our_heads.py': '"""Our members: imputed IPCW horizon classifiers and a pairwise ranker on a compact clinical feature set."""\nimport numpy as np\nfrom common import rank01\nfrom features import build_features, usable\nfrom k1 import K2, MEAS, H7\nfrom pub_models import Horizons, Bag, PairLogit, Imputed\n\nCLIN = [c for c in K2 if c != "p_stageinit_na"]\nCLIN_MEAS = CLIN + MEAS\n\n\ndef our_members():\n    bag = lambda cols: Bag(lambda s: Horizons(cols=cols, horizons=H7, seed=s), seeds=(0, 1, 2))\n    return {"hz_clin": Imputed(bag(CLIN), CLIN), "hz_meas": Imputed(bag(CLIN_MEAS), CLIN_MEAS),\n            "pair": Imputed(PairLogit(cols=CLIN, l2=0.5), CLIN)}\n\n\ndef our_heads(train, tabs, test, ttabs, T, E):\n    F = build_features(train, tabs).reset_index(drop=True)\n    FT = build_features(test, ttabs).reset_index(drop=True)\n    keep = usable(F)\n    F, FT = F[keep], FT.reindex(columns=keep)\n    out = {}\n    for n, m in our_members().items():\n        m.fit(F, T, E)\n        out[n] = np.full(len(test), np.nan)\n        for _, idx in test.groupby("STUDYTYPE").indices.items():\n            out[n][idx] = rank01(m.predict(FT.iloc[idx]))\n    return out\n\n\ndef wide_heads(train, tabs, test, ttabs, T, E):\n    """The same two learners on the public wide clinical columns (used for trial patients)."""\n    import public_wide as pw\n    F, FT = pw.prepare(train, tabs, test, ttabs)\n    c = pw.clinical_fields\n    ms = {"hz_wide": Imputed(Horizons(cols=c, horizons=H7), c), "pair_wide": Imputed(PairLogit(cols=c, l2=1.0), c)}\n    out = {}\n    for n, m in ms.items():\n        m.fit(F, T, E)\n        out[n] = np.full(len(test), np.nan)\n        for _, idx in test.groupby("STUDYTYPE").indices.items():\n            out[n][idx] = rank01(m.predict(FT.iloc[idx]))\n    return out\n'}
_chdir = _tf.mkdtemp(prefix="ch_mods_")
for _fn, _txt in CH_MODULES.items():
    (_P(_chdir) / _fn).write_text(_txt)
_sys.path.insert(0, _chdir)
import our_heads as choh

from scipy.stats import norm


def _ch_probit(a):
    a = np.asarray(a, float)
    n = len(a)
    if n <= 4:
        return (rankdata(a) - 0.5) / n
    r = rankdata(a, method="average")
    return norm.ppf(np.clip((r - 0.5) / n, 1e-4, 1.0 - 1e-4))


def build_panel(raw, index):
    p = raw.set_index("USUBJID").loc[index]
    return pd.DataFrame({
        "grade": p["HISTGRAD"].replace(99, np.nan).astype(float),
        "ER": p["RECSTATUS1"].astype(float),
        "PR": p["RECSTATUS2"].astype(float),
        "menostat": p["MENOSTAT"].astype(float),
        "age": p["AGEGROUP"].astype(float),
    }, index=index)


t = y["PROGRESSDAY"].to_numpy(float)
e = y["PROGRESS"].to_numpy(int)
X = Xd.to_numpy(float)
P = build_panel(train_raw, Xd.index).to_numpy(float)   # 5-feature clinical panel (train)
B = build_bio_features(train_raw, DATA, "train").reindex(Xd.index).to_numpy(float)  # bio features
folds = make_folds(t, e, n_splits=5, seed=SEED)

oof = {"xgb_cox": np.zeros(len(X)), "xgb_aft": np.zeros(len(X))}
if HAVE_CATBOOST:
    oof["cat_aft"] = np.zeros(len(X))
    oof["bio"] = np.zeros(len(X))
if HAVE_SKSURV:
    oof["rsf"] = np.zeros(len(X))
    oof["coxnet"] = np.zeros(len(X))
    oof["panel"] = np.zeros(len(X))
oof["pair"] = np.zeros(len(X))

# compact-clinical head (leader Compact_IPCW_P)
_ch_tabs = {tt: pd.read_csv(DATA / "train" / f"{tt}.csv", dtype={"USUBJID": "string"})
            for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
CHF = choh.build_features(train_raw, _ch_tabs).reset_index(drop=True)
CHF = CHF[choh.usable(CHF)]
CH_MEMBERS = choh.our_members()
t_res = np.maximum(t - 99.0, 1.0)
oof["compact"] = np.zeros(len(X))

for k, (tr, va) in enumerate(folds):
    oof["xgb_cox"][va] = xgb_cox_predict(X[tr], t[tr], e[tr], X[va])
    oof["xgb_aft"][va] = xgb_aft_predict(X[tr], t[tr], e[tr], X[va])
    if HAVE_CATBOOST:
        oof["cat_aft"][va] = cat_surv_aft_predict(X[tr], t[tr], e[tr], X[va])
        oof["bio"][va] = cat_surv_aft_predict(B[tr], t[tr], e[tr], B[va])
    if HAVE_SKSURV:
        oof["rsf"][va] = rsf_predict(X[tr], t[tr], e[tr], X[va])
        oof["coxnet"][va] = coxnet_predict(X[tr], t[tr], e[tr], X[va])
        oof["panel"][va] = coxnet_predict(P[tr], t[tr], e[tr], P[va])
    oof["pair"][va] = pair_logit_predict(B[tr], t[tr], e[tr], B[va])
        for _m in CH_MEMBERS.values():
            _m.fit(CHF.iloc[tr], t_res[tr], e[tr])
        oof["compact"][va] = _ch_probit(np.mean([_ch_probit(_m.predict(CHF.iloc[va])) for _m in CH_MEMBERS.values()], axis=0))
    print(f"fold {k} done")

rk = lambda a: rankdata(a) / len(a)
for k, v in oof.items():
    print(f"{k:8s} OOF C = {c_index(v, t, e):.4f}")

blend_oof = np.mean([rk(v) for v in oof.values()], axis=0)
print(f"equal rank blend of {len(oof)} models: OOF C = {c_index(blend_oof, t, e):.4f} (best in 5-seed CV)")


Xte = Xted.to_numpy(float)
Pte = build_panel(test_raw, Xted.index).to_numpy(float)   # 5-feature clinical panel (test)
Bte = build_bio_features(test_raw, DATA, "test").reindex(Xted.index).to_numpy(float)  # bio (test)
test_study = test_raw.set_index("USUBJID").loc[Xted.index, "STUDYTYPE"].to_numpy()


def bagged_test_predict(model_fn, seeds=(SEED, 2025)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = model_fn(X[tr], t[tr], e[tr], Xte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


def panel_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = coxnet_predict(P[tr], t[tr], e[tr], Pte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


def bio_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = cat_surv_aft_predict(B[tr], t[tr], e[tr], Bte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


def pair_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = pair_logit_predict(B[tr], t[tr], e[tr], Bte, seed=sd)
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


scores = {
    "xgb_cox": bagged_test_predict(xgb_cox_predict, seeds=(SEED, 2025)),
    "xgb_aft": bagged_test_predict(xgb_aft_predict, seeds=(SEED, 2025)),
}
if HAVE_CATBOOST:
    scores["cat_aft"] = bagged_test_predict(cat_surv_aft_predict, seeds=(SEED,))
    scores["bio"] = bio_bagged(seeds=(SEED,))
if HAVE_SKSURV:
    scores["rsf"] = bagged_test_predict(rsf_predict, seeds=(SEED,))
    scores["coxnet"] = bagged_test_predict(coxnet_predict, seeds=(SEED,))
    scores["panel"] = panel_bagged(seeds=(SEED,))
scores["pair"] = pair_bagged(seeds=(SEED,))

# compact-clinical head (leader Compact_IPCW_P) — test prediction
_ch_tabs_te = {tt: pd.read_csv(DATA / "test" / f"{tt}.csv", dtype={"USUBJID": "string"})
               for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
CHFT = choh.build_features(test_raw, _ch_tabs_te).reset_index(drop=True)
CHFT = CHFT.reindex(columns=CHF.columns)


def compact_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            for _m in CH_MEMBERS.values():
                _m.fit(CHF.iloc[tr], t_res[tr], e[tr])
            p = _ch_probit(np.mean([_ch_probit(_m.predict(CHFT)) for _m in CH_MEMBERS.values()], axis=0))
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


scores["compact"] = compact_bagged(seeds=(SEED,))


def stratum_rank_blend(score_dict, strata, weights=None):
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


dtr_full = xgb.DMatrix(X, label=np.where(e == 1, t, -t), missing=np.nan,
                       feature_names=list(Xd.columns))
bst_full = xgb.train(COX_PARAMS, dtr_full, num_boost_round=N_ROUNDS_COX)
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
