"""Comprehensive EDA for the Novartis breast-cancer competition.

Writes figures to reports/eda/figures, tables to reports/eda/tables, and a JSON
summary of headline numbers for the written EDA report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from build_features import build_datasets  # noqa: E402
from metrics import _c_index_one  # noqa: E402

OUT = ROOT / "reports" / "eda"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 150, "axes.titleweight": "bold"})
PAL = ["#2E5EAA", "#D1495B", "#7F9A65", "#E29B3A", "#8064A2"]

FILES = ["train.csv", "test.csv"] + [
    f"{s}/{t}.csv" for s in ("train", "test")
    for t in ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")
]


def raw_overview():
    rows = []
    for rel in FILES:
        d = pd.read_csv(ROOT / "data" / rel, low_memory=False)
        rows.append(
            {
                "file": rel,
                "rows": len(d),
                "cols": d.shape[1],
                "patients": d["USUBJID"].nunique(),
                "dup_rows": int(d.duplicated().sum()),
                "cells_missing_pct": round(100 * d.isna().to_numpy().mean(), 1),
                "mem_kb": round(d.memory_usage(deep=True).sum() / 1024, 1),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "file_overview.csv", index=False)
    return df


def km_plot(ax, groups: pd.Series, t, e, title, order=None, max_t=2100):
    kmf = KaplanMeierFitter()
    levels = order or sorted(groups.dropna().unique())
    for i, lv in enumerate(levels):
        m = (groups == lv).to_numpy()
        if m.sum() < 5:
            continue
        kmf.fit(t[m], e[m], label=str(lv))
        kmf.plot_survival_function(ax=ax, ci_show=False, color=PAL[i % len(PAL)], lw=1.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Days since baseline")
    ax.set_ylabel("Progression-free survival")
    ax.set_xlim(0, max_t)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    return ax


def main():
    summary = {}
    train_raw = pd.read_csv(ROOT / "data/train.csv", low_memory=False)
    test_raw = pd.read_csv(ROOT / "data/test.csv", low_memory=False)
    train_long = {
        t: pd.read_csv(ROOT / "data/train" / f"{t}.csv", low_memory=False)
        for t in ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")
    }
    test_long = {
        t: pd.read_csv(ROOT / "data/test" / f"{t}.csv", low_memory=False)
        for t in ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")
    }

    # ---------------------------------------------------------------- file audit
    fo = raw_overview()
    summary["files"] = fo.to_dict(orient="records")

    t = train_raw["PROGRESSDAY"].to_numpy(float)
    e = train_raw["PROGRESS"].to_numpy(int)
    summary["n_train"] = int(len(train_raw))
    summary["n_test_placeholder"] = int(len(test_raw))
    summary["n_features_raw"] = int(train_raw.shape[1] - 4)  # minus ID, PROGRESS, PROGRESSDAY, STUDYTYPE
    summary["event_rate"] = round(float(e.mean()), 4)
    summary["n_events"] = int(e.sum())
    summary["n_censored"] = int((e == 0).sum())
    summary["time_min"] = float(t.min())
    summary["time_median"] = float(np.median(t))
    summary["time_max"] = float(t.max())
    q = np.percentile(t, [10, 25, 50, 75, 90])
    summary["time_quantiles"] = {f"p{int(p)}": float(v) for p, v in zip([10, 25, 50, 75, 90], q)}

    km = KaplanMeierFitter().fit(t, e)
    summary["km_median_pfs"] = float(km.median_survival_time_)
    for d in [180, 365, 730, 1095, 1460]:
        summary[f"km_surv_{d}d"] = round(float(km.predict(d)), 4)
    # events within 12/24/36 months among those at risk
    summary["pct_events_by_365"] = round(float((e[t <= 365].sum() / e.sum()) * 100), 1)

    # ----------------------------------------------------------- column audit
    num = train_raw.drop(columns=["USUBJID", "PROGRESS", "PROGRESSDAY"])
    null_ct = num.isna().sum().sort_values(ascending=False)
    all_zero = [c for c in num.columns if num[c].fillna(0).abs().sum() == 0]
    constant = [c for c in num.columns if num[c].nunique(dropna=False) <= 1]
    summary["all_zero_cols"] = all_zero
    summary["constant_cols"] = constant
    summary["n_all_zero"] = len(all_zero)
    summary["n_constant"] = len(constant)
    summary["n_cols_any_missing"] = int((null_ct > 0).sum())
    audit = pd.DataFrame({"column": num.columns,
                          "dtype": [str(num[c].dtype) for c in num.columns],
                          "n_missing": [int(num[c].isna().sum()) for c in num.columns],
                          "pct_missing": [round(100 * num[c].isna().mean(), 2) for c in num.columns],
                          "n_unique": [int(num[c].nunique(dropna=False)) for c in num.columns],
                          "min": [num[c].min(skipna=True) for c in num.columns],
                          "max": [num[c].max(skipna=True) for c in num.columns],
                          "all_zero": [c in all_zero for c in num.columns]})
    audit.to_csv(TAB / "column_audit.csv", index=False)
    audit.sort_values("pct_missing", ascending=False).head(60).to_csv(TAB / "top_missing_columns.csv", index=False)

    # missingness by block
    blocks = {
        "Baseline demographics/clinical": ["ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEINITDAY",
                                          "STAGEBSL", "META", "LOC", "HISTGRAD"],
        "METALOC (6)": [f"METALOC{i}" for i in range(1, 7)],
        "RECSTATUS (3)": [f"RECSTATUS{i}" for i in range(1, 4)],
        "THERAPY (5)": [f"THERAPY{i}" for i in range(1, 6)],
        "AEACNRIB": ["AEACNRIB"],
        "SAE counts": ["SAECOUNT"] + [c for c in num.columns if c.startswith(("SAESOC_", "SAEHLG_"))],
        "CTC counts": ["CTCCOUNT"] + [c for c in num.columns if c.startswith(("CTCSOC_", "CTCHLG_"))],
        "MH counts": ["MHCOUNT"] + [c for c in num.columns if c.startswith(("MHSOC_", "MHHLG_"))],
        "CM counts": ["CMCOUNT"] + [c for c in num.columns if c.startswith("CMATC_")],
    }
    msg = {}
    for k, cols in blocks.items():
        sub = num[cols]
        msg[k] = {"n_cols": len(cols),
                  "mean_missing_pct": round(100 * sub.isna().to_numpy().mean(), 1),
                  "any_missing_pct": round(100 * sub.isna().any(axis=1).mean(), 1),
                  "all_missing_pct": round(100 * sub.isna().all(axis=1).mean(), 1)}
    summary["missing_blocks"] = msg
    pd.DataFrame(msg).T.to_csv(TAB / "missing_by_block.csv")

    # ------------------------------------------------------------- engineered features
    X, y, Xte = build_datasets(ROOT / "data")
    X = X.replace([np.inf, -np.inf], np.nan)
    summary["n_features_engineered"] = int(X.shape[1])
    summary["n_test_engineered"] = int(Xte.shape[1])
    summary["n_test_patients"] = int(len(Xte))

    # feature groups
    def grp(c):
        if c.startswith(("VS_",)):
            return "VS"
        if c.startswith("ECOG_") or c == "has_ECOG":
            return "ECOG"
        if c.startswith(("ECG_")):
            return "ECG"
        if c.startswith(("QS1_", "QS2_", "QS_")):
            return "QoL"
        if c.startswith(("PM_", "PR_", "PS_", "has_Prior")):
            return "Prior therapy"
        if c.startswith(("SAE", "CTC", "MH", "CM", "has_")):
            return "Safety/history counts"
        return "Baseline"

    # -------------------------------------------------------- univariate C-index
    rows = []
    for c in X.columns:
        s = pd.to_numeric(X[c], errors="coerce")
        m = s.notna().to_numpy()
        if m.sum() < 50 or s[m].nunique() < 2:
            continue
        c1 = _c_index_one(s[m].to_numpy(), t[m], e[m])
        if np.isnan(c1):
            continue
        direction = 1 if c1 >= 0.5 else -1
        rows.append({"feature": c, "group": grp(c), "c_index": round(max(c1, 1 - c1), 4),
                     "direction": "higher=risk" if direction == 1 else "lower=risk",
                     "n": int(m.sum()), "missing_pct": round(100 * (1 - m.mean()), 1),
                     "n_unique": int(s[m].nunique())})
    uni = pd.DataFrame(rows).sort_values("c_index", ascending=False).reset_index(drop=True)
    uni.to_csv(TAB / "univariate_cindex.csv", index=False)
    summary["n_features_tested_univariate"] = int(len(uni))
    summary["uni_top20"] = uni.head(20).to_dict(orient="records")
    summary["uni_n_above_0.55"] = int((uni.c_index > 0.55).sum())
    summary["uni_n_above_0.60"] = int((uni.c_index > 0.60).sum())
    summary["uni_median"] = round(float(uni.c_index.median()), 4)

    # ----------------------------------------------------------- univariate logrank for categoricals
    cats = ["AGEGROUP", "STAGEBSL", "META", "LOC", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
            "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "METALOC1", "METALOC2", "METALOC3",
            "METALOC4", "METALOC5", "METALOC6", "MENOSTAT", "ETHNIC", "HISTGRAD", "AEACNRIB"]
    lr_rows = []
    for c in cats:
        g = train_raw[c]
        m = g.notna()
        if g[m].nunique() < 2:
            continue
        stat = multivariate_logrank_test(t[m], g[m], e[m])
        lr_rows.append({"variable": c, "levels": g[m].nunique(), "logrank_p": round(float(stat.p_value), 5)})
    lr = pd.DataFrame(lr_rows).sort_values("logrank_p")
    lr.to_csv(TAB / "logrank_categorical.csv", index=False)
    summary["logrank"] = lr.to_dict(orient="records")

    # ------------------------------------------------------------- figures
    # 1. outcome distribution + overall KM
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    bins = np.arange(0, 2600, 100)
    axes[0].hist([t[e == 1], t[e == 0]], bins=bins, stacked=True, color=[PAL[1], PAL[0]],
                 label=["Progression", "Censored"], edgecolor="white", linewidth=0.4)
    axes[0].axvline(99, color="black", ls="--", lw=1)
    axes[0].text(110, axes[0].get_ylim()[1] * 0.9, "Day-99 landmark", fontsize=8)
    axes[0].set_title(f"PROGRESSDAY (n={len(t)}, events={int(e.sum())})")
    axes[0].set_xlabel("Days since baseline")
    axes[0].set_ylabel("Patients")
    axes[0].legend(fontsize=8, frameon=False)
    km_plot(axes[1], pd.Series("All patients", index=train_raw.index), t, e, "Kaplan-Meier, overall")
    km.plot_survival_function(ax=axes[1], ci_show=True, color=PAL[0], lw=2, show_censors=False)
    axes[1].legend_.remove()
    axes[1].set_title(f"KM overall — median {km.median_survival_time_:.0f} d")
    # KM by stage
    stage_lab = train_raw["STAGEBSL"].map({8: "Stage IV", 7: "Stage IIIC", 6: "Stage IIIB", 5: "IIIA",
                                           4: "IIB", 3: "IIA", 1: "IA"}).fillna("Missing")
    km_plot(axes[2], stage_lab, t, e, "KM by baseline stage (99% Stage IV)")
    fig.tight_layout()
    fig.savefig(FIG / "01_outcome_overview.png")
    plt.close(fig)

    # 2. KM subgroups
    AGE_LAB = {1: "<50", 2: "50-59", 3: "60-69", 4: "70-79", 5: "80+"}
    # ECOG_first is the earliest record; use baseline (<=day 0) if present else first
    ecog_plot = X["ECOG_first"].clip(upper=2).fillna(-1)
    ecog_plot = ecog_plot.map({0: "ECOG 0", 1: "ECOG 1", 2: "ECOG 2+", -1: "No ECOG"}).fillna("No ECOG")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    km_plot(axes[0, 0], train_raw["AGEGROUP"].map(AGE_LAB), t, e, "KM by age group")
    km_plot(axes[0, 1], train_raw["STAGEBSL"].map({8: "Stage IV", 7: "Stage IIIC", 6: "Stage IIIB", 5: "IIIA",
                                                    4: "IIB", 3: "IIA", 1: "IA"}).fillna("Missing"),
            t, e, "KM by baseline stage")
    km_plot(axes[0, 2], train_raw["RECSTATUS2"].fillna(-1).map({0: "PR-HER2-negative", 1: "PR-HER2-positive", -1: "Missing"}),
            t, e, "KM by RECSTATUS2 (masked receptor)")
    km_plot(axes[1, 0], ecog_plot, t, e, "KM by first ECOG")
    km_plot(axes[1, 1], train_raw["THERAPY1"].map({0: "No fulvestrant", 1: "Fulvestrant (SERD)"}),
            t, e, "KM by SERD (THERAPY1)")
    km_plot(axes[1, 2], train_raw["METALOC4"].map({0: "No site-4 metastasis", 1: "Site-4 metastasis"}),
            t, e, "KM by METALOC4")
    fig.suptitle("Progression-free survival by key baseline strata (Kaplan-Meier)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "02_km_subgroups.png")
    plt.close(fig)

    # 3. missingness figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig_a = axes[0]
    mb = pd.DataFrame(msg).T.reset_index().rename(columns={"index": "block"})
    sns.barplot(data=mb, y="block", x="mean_missing_pct", ax=fig_a, color=PAL[0])
    fig_a.set_title("Mean missing % by block (train.csv)")
    fig_a.set_xlabel("Mean missing % of cells")
    fig_a.set_ylabel("")
    top_miss = null_ct[null_ct > 0].head(25)
    axes[1].barh(range(len(top_miss)), 100 * top_miss.values / len(train_raw), color=PAL[1])
    axes[1].set_yticks(range(len(top_miss)))
    axes[1].set_yticklabels(top_miss.index, fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_title("Top 25 columns by missing %")
    axes[1].set_xlabel("% missing")
    fig.tight_layout()
    fig.savefig(FIG / "03_missingness.png")
    plt.close(fig)

    # 4. top univariate C index
    top = uni.head(30).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 8))
    colors = {"Baseline": PAL[0], "Prior therapy": PAL[1], "ECOG": PAL[2], "ECG": PAL[3],
              "VS": PAL[4], "QoL": "#4C9F70", "Safety/history counts": "#8D6E63"}
    ax.barh(range(len(top)), top["c_index"] - 0.5, left=0.5, color=[colors.get(g, "#888") for g in top["group"]])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=8)
    ax.axvline(0.5, color="black", lw=0.8)
    ax.set_xlim(0.5, max(0.62, top["c_index"].max() + 0.01))
    ax.set_title("Top 30 features by univariate Harrell C-index (direction-agnostic)")
    ax.set_xlabel("Harrell's C (0.5 = no signal)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, colors.keys(), fontsize=8, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "04_univariate_cindex.png")
    plt.close(fig)

    # 5. longitudinal coverage
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    cov = pd.DataFrame({
        "table": ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"],
    })
    cov["patients"] = [train_long[x]["USUBJID"].nunique() for x in cov.table]
    cov["rows"] = [len(train_long[x]) for x in cov.table]
    cov["pct_patients"] = (100 * cov.patients / len(train_raw)).round(1)
    cov["rows_per_patient"] = (cov.rows / cov.patients).round(2)
    cov.to_csv(TAB / "longitudinal_coverage.csv", index=False)
    summary["longitudinal_coverage"] = cov.to_dict(orient="records")
    sns.barplot(data=cov, x="table", y="pct_patients", ax=axes[0], color=PAL[0])
    for i, r in cov.iterrows():
        axes[0].text(i, r.pct_patients + 1, f"{r.rows_per_patient}x", ha="center", fontsize=8)
    axes[0].set_title("Patient coverage by table (% of 1,146); label = rows/patient")
    axes[0].set_ylabel("% patients with ≥1 record")
    axes[0].set_ylim(0, 110)
    axes[0].tick_params(axis="x", rotation=20)

    daycols = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
    for i, (tb, dc) in enumerate(daycols.items()):
        dd = train_long[tb][dc].dropna()
        axes[1].hist(dd, bins=np.arange(-40, 105, 10), histtype="step", lw=2, label=tb, color=PAL[i % len(PAL)])
    axes[1].axvline(99, color="black", ls="--", lw=1)
    axes[1].set_title("Assessment day distribution (all tables, through Day 99)")
    axes[1].set_xlabel("Day")
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "05_longitudinal_coverage.png")
    plt.close(fig)

    # 6. trajectories / distributions
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    vs = train_long["VS"].copy()
    base_w = vs[vs["VSTESTDAY"] <= 0].groupby("USUBJID")["WEIGHT"].last()
    vs = vs.dropna(subset=["WEIGHT"]).sort_values(["USUBJID", "VSTESTDAY"])
    vs["base_w"] = vs["USUBJID"].map(base_w)
    vs["wdiff_pct"] = 100 * (vs["WEIGHT"] - vs["base_w"]) / vs["base_w"]
    vs["week"] = (vs["VSTESTDAY"] / 14).round() * 14
    wtr = vs.dropna(subset=["wdiff_pct"]).groupby("week")["wdiff_pct"].agg(["mean", "sem", "count"])
    wtr = wtr[(wtr["count"] >= 20) & (wtr.index >= 0)]
    axes[0, 0].errorbar(wtr.index, wtr["mean"], yerr=1.96 * wtr["sem"], marker="o", ms=3,
                        color=PAL[0], lw=1.5, capsize=2)
    axes[0, 0].axhline(0, color="black", lw=0.8)
    axes[0, 0].set_title("Mean weight change from baseline (±95% CI)")
    axes[0, 0].set_xlabel("Day")
    axes[0, 0].set_ylabel("% change")

    ec = train_long["ECOG"].copy()
    ec["period"] = pd.cut(ec["ECOGDAY"], [-1, 0, 30, 60, 99], labels=["Baseline", "d1-30", "d31-60", "d61-99"])
    ecm = ec.groupby(["period", "ECOG"], observed=True).size().unstack(fill_value=0)
    ecm = ecm.div(ecm.sum(axis=1), axis=0)
    cmap = plt.get_cmap("Blues_r")
    bottom = np.zeros(len(ecm))
    for j, col in enumerate(ecm.columns):
        axes[0, 1].bar(ecm.index.astype(str), ecm[col].values, bottom=bottom,
                       color=cmap(j / max(1, len(ecm.columns) - 1)), label=f"ECOG {int(col)}")
        bottom += ecm[col].values
    axes[0, 1].set_title("ECOG distribution by period")
    axes[0, 1].set_ylabel("Proportion")
    axes[0, 1].set_xlabel("")
    axes[0, 1].legend(fontsize=7, frameon=False, loc="lower left", ncol=2)

    def binned_mean(df, daycol, cols, binw=28):
        d = df[(df[daycol] >= 0) & (df[daycol] <= 99)].copy()
        d["bin"] = (d[daycol] // binw) * binw
        return d.groupby("bin")[cols].agg(["mean", "count"])

    q1b = binned_mean(train_long["QS1"], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"])
    for i, c in enumerate(["SCORE1", "SCORE2", "SCORE3"]):
        axes[0, 2].plot(q1b.index, q1b[(c, "mean")], marker="o", ms=3, lw=1.4, label=c, color=PAL[i])
    axes[0, 2].set_title("QLQ-C30 mean scores (28-day bins)")
    axes[0, 2].set_xlabel("Day")
    axes[0, 2].set_ylabel("Score (0-100)")
    axes[0, 2].legend(fontsize=8, frameon=False)

    q2b = binned_mean(train_long["QS2"], "QSDAY", ["SCORE4", "SCORE5"])
    for i, c in enumerate(["SCORE4", "SCORE5"]):
        axes[1, 0].plot(q2b.index, q2b[(c, "mean")], marker="o", ms=3, lw=1.4, label=c, color=PAL[i + 2])
    axes[1, 0].set_title("QLQ-BR23 mean scores (28-day bins)")
    axes[1, 0].set_xlabel("Day")
    axes[1, 0].set_ylabel("Score (0-100)")
    axes[1, 0].legend(fontsize=8, frameon=False)

    ecg = train_long["ECG"].copy()
    axes[1, 1].hist(ecg["QTCFTIME"].dropna().clip(300, 600), bins=60, color=PAL[3], edgecolor="white")
    axes[1, 1].axvline(480, color=PAL[1], ls="--", lw=1.2)
    axes[1, 1].axvline(500, color="black", ls="--", lw=1.2)
    axes[1, 1].set_title("QTcF distribution (x-axis clipped 300-600 ms)")
    axes[1, 1].set_xlabel("ms")
    axes[1, 1].text(482, axes[1, 1].get_ylim()[1] * 0.9, "480", color=PAL[1], fontsize=8)
    axes[1, 1].text(502, axes[1, 1].get_ylim()[1] * 0.8, "500", color="black", fontsize=8)
    summary["qtcf_gt480_pct"] = round(100 * float((ecg["QTCFTIME"] > 480).mean()), 2)
    summary["qtcf_gt500_pct"] = round(100 * float((ecg["QTCFTIME"] > 500).mean()), 2)
    summary["qtcf_max"] = float(ecg["QTCFTIME"].max())

    # prior therapy
    pm = train_long["PriorMED"]
    axes[1, 2].hist(train_raw["SAECOUNT"], bins=range(0, 10), alpha=0.6, label="SAE", color=PAL[1])
    axes[1, 2].hist(train_raw["CTCCOUNT"], bins=range(0, 10), alpha=0.6, label="CTCAE G≥3", color=PAL[0])
    axes[1, 2].hist(train_raw["MHCOUNT"], bins=range(0, 21), alpha=0.5, label="Medical history", color=PAL[2])
    axes[1, 2].set_title("Event/history counts distribution")
    axes[1, 2].set_xlabel("Count")
    axes[1, 2].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "06_longitudinal_quality.png")
    plt.close(fig)

    # 7. prior therapy & event rate
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    er = train_raw.groupby("AGEGROUP")["PROGRESS"].mean()
    axes[0].bar([AGE_LAB.get(i, str(i)) for i in er.index], 100 * er.values, color=PAL[0])
    axes[0].set_title("Event (progression) rate by age group")
    axes[0].set_xlabel("Age group (years)")
    axes[0].set_ylabel("% progressed")
    for i, v in enumerate(er.values):
        axes[0].text(i, 100 * v + 1, f"{100*v:.0f}%", ha="center", fontsize=8)

    pm_n = train_raw["USUBJID"].map(pm.groupby("USUBJID").size()).fillna(0).astype(int).clip(upper=4)
    er2 = train_raw.groupby(pm_n)["PROGRESS"].agg(["mean", "size"])
    axes[1].bar(er2.index.astype(str), 100 * er2["mean"], color=PAL[1])
    axes[1].set_title("Event rate by number of prior systemic regimens")
    axes[1].set_xlabel("Prior regimens (4 = 4+)")
    axes[1].set_ylabel("% progressed")
    for i, (v, n) in enumerate(zip(er2["mean"], er2["size"])):
        axes[1].text(i, 100 * v + 1, f"n={n}", ha="center", fontsize=7)

    cov = train_raw["USUBJID"].map(pm.groupby("USUBJID").size()).fillna(0)
    km_plot(axes[2], cov.gt(0).map({True: "Any prior systemic therapy", False: "None recorded"}),
            t, e, "KM by any prior systemic therapy")
    fig.tight_layout()
    fig.savefig(FIG / "07_prior_therapy.png")
    plt.close(fig)

    # 8. categorical event rates
    cat_cols = ["STAGEBSL", "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
                "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
                "META", "LOC", "MENOSTAT", "HISTGRAD"]
    rows = []
    for c in cat_cols:
        for lv, d in train_raw.groupby(c):
            if len(d) >= 15:
                kmf = KaplanMeierFitter().fit(d["PROGRESSDAY"], d["PROGRESS"])
                rows.append({"variable": c, "level": str(lv), "n": len(d),
                             "event_rate": round(float(d["PROGRESS"].mean()), 3),
                             "median_pfs": float(kmf.median_survival_time_)})
    cev = pd.DataFrame(rows)
    cev.to_csv(TAB / "categorical_event_rates.csv", index=False)
    binvars = ["METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
               "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "THERAPY1", "THERAPY2", "THERAPY3",
               "THERAPY4", "META", "LOC"]
    fig, ax = plt.subplots(figsize=(11, 7))
    yy = np.arange(len(binvars))
    for i, c in enumerate(binvars):
        d0 = train_raw.loc[train_raw[c] == 0, "PROGRESS"]
        d1 = train_raw.loc[train_raw[c] == 1, "PROGRESS"]
        if len(d0):
            ax.barh(i - 0.19, d0.mean(), height=0.38, color=PAL[0], label="level 0" if i == 0 else None)
            ax.text(d0.mean() + 0.004, i - 0.19, f"{100*d0.mean():.0f}% (n={len(d0)})", va="center", fontsize=7)
        if len(d1):
            ax.barh(i + 0.19, d1.mean(), height=0.38, color=PAL[1], label="level 1" if i == 0 else None)
            ax.text(d1.mean() + 0.004, i + 0.19, f"{100*d1.mean():.0f}% (n={len(d1)})", va="center", fontsize=7)
    ax.set_yticks(yy)
    ax.set_yticklabels(binvars)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Proportion progressing")
    ax.set_title("Event (progression) rate by binary baseline indicator level")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "08_categorical_event_rates.png")
    plt.close(fig)

    # 10. early-window trajectories by eventual outcome
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    ev = train_raw.set_index("USUBJID")["PROGRESS"]
    wdf = vs.copy()
    wdf["ev"] = wdf["USUBJID"].map(ev)
    wdf = wdf[(wdf["VSTESTDAY"] >= 0) & (wdf["VSTESTDAY"] <= 99)].dropna(subset=["wdiff_pct"])
    wdf["bin"] = (wdf["VSTESTDAY"] // 21) * 21
    for k, lab, c in [(0, "Censored (no progression)", PAL[0]), (1, "Progressed later", PAL[1])]:
        g = wdf[wdf.ev == k].groupby("bin")["wdiff_pct"].agg(["mean", "sem", "count"])
        g = g[g["count"] >= 10]
        axes[0, 0].errorbar(g.index, g["mean"], yerr=1.96 * g["sem"], marker="o", ms=3, lw=1.5,
                            capsize=2, color=c, label=lab)
    axes[0, 0].axhline(0, color="black", lw=0.8)
    axes[0, 0].set_title("Weight change % in Days 0-99 by eventual outcome")
    axes[0, 0].set_xlabel("Day")
    axes[0, 0].legend(fontsize=8, frameon=False)

    for ax, (tb, daycol, cols, title) in zip(
            [axes[0, 1], axes[1, 0], axes[1, 1]],
            [("ECOG", "ECOGDAY", ["ECOG"], "Mean ECOG in Days 0-99 by eventual outcome"),
             ("QS1", "QSDAY", ["SCORE1", "SCORE3"], "Mean QLQ-C30 in Days 0-99 by eventual outcome"),
             ("QS2", "QSDAY", ["SCORE4", "SCORE5"], "Mean QLQ-BR23 in Days 0-99 by eventual outcome")]):
        dd = train_long[tb].copy()
        dd = dd[(dd[daycol] >= 0) & (dd[daycol] <= 99)]
        dd["ev"] = dd["USUBJID"].map(ev)
        dd["bin"] = (dd[daycol] // 21) * 21
        for c in cols:
            for k in (0, 1):
                g = dd[dd.ev == k].groupby("bin")[c].agg(["mean", "sem", "count"])
                g = g[g["count"] >= 10]
                ls = "-" if k == 1 else "--"
                ax.plot(g.index, g["mean"], ls=ls, marker="o", ms=3, lw=1.4,
                        color=PAL[1] if k == 1 else PAL[0],
                        label=f"{c} ({'progressed' if k == 1 else 'censored'})")
        ax.set_title(title)
        ax.set_xlabel("Day")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "10_early_trajectories_by_outcome.png")
    plt.close(fig)

    # 11. KM by early-window deterioration indicators
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ew = pd.Series("ECOG stable/improved", index=train_raw.index)
    if "ECOG_worsened" in X:
        ew = X["ECOG_worsened"].map({1.0: "ECOG worsened", 0.0: "ECOG stable/improved"})
        ew = ew.reindex(train_raw["USUBJID"]).fillna("No ECOG data").to_numpy()
    km_plot(axes[0], pd.Series(ew), t, e, "KM by ECOG worsening over Days 0-99")
    wloss = X["VS_WEIGHT_change"] / X["VS_WEIGHT_base"] * 100
    wl = pd.Series(np.where(wloss.isna(), "No weight data", np.where(wloss <= -5, "≥5% weight loss",
                                                                     "<5% weight loss")))
    km_plot(axes[1], wl, t, e, "KM by ≥5% weight loss over Days 0-99")
    if "QS1_SCORE1_last" in X:
        qs = X["QS1_SCORE1_last"].reindex(train_raw["USUBJID"]).to_numpy()
        med = np.nanmedian(qs)
        ql = pd.Series(np.where(np.isnan(qs), "No QoL data",
                                np.where(qs <= med, f"QLQ-C30 global ≤ {med:.0f}", f"QLQ-C30 global > {med:.0f}")))
        km_plot(axes[2], ql, t, e, "KM by latest (≤Day 99) QLQ-C30 global health")
    fig.tight_layout()
    fig.savefig(FIG / "11_km_early_indicators.png")
    plt.close(fig)
    for nm, ser in [("ECOG_worsened", pd.Series(ew)), ("weight_loss_5pct", wl)]:
        gg = pd.Series(ser)
        if gg.nunique() >= 2:
            stat = multivariate_logrank_test(t, gg, e)
            summary.setdefault("early_indicator_logrank", {})[nm] = round(float(stat.p_value), 5)

    # 9. top feature correlations + correlation with follow-up time (leakage check)
    topn = uni.head(22)["feature"].tolist()
    corr = X[topn].assign(**{"log_PROGRESSDAY": np.log(t)}).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="vlag", center=0, ax=ax, annot=False, cbar_kws={"shrink": 0.7})
    ax.set_title("Spearman correlation among top-22 univariate features and log(follow-up)")
    fig.tight_layout()
    fig.savefig(FIG / "09_top_feature_correlation.png")
    plt.close(fig)

    # check suspicious correlation of features with follow-up length
    maxcorr = corr["log_PROGRESSDAY"].drop("log_PROGRESSDAY").abs().sort_values(ascending=False)
    summary["max_abs_spearman_with_log_time"] = {k: round(float(v), 3) for k, v in maxcorr.head(8).items()}

    # save summary
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ["n_train", "event_rate", "n_events", "time_median",
                                               "km_median_pfs", "n_features_raw", "n_features_engineered",
                                               "n_all_zero", "n_constant", "n_cols_any_missing",
                                               "uni_n_above_0.55", "uni_n_above_0.60"]}, indent=2))
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
    print("tables:", sorted(p.name for p in TAB.glob("*.csv")))


if __name__ == "__main__":
    main()
