"""Dictionary-annotated EDA v3 — one GRAPH per variable (visualization-first).

For every baseline and longitudinal variable: an appropriate figure (categorical -> count +
event-rate bars; continuous -> histogram split by event + binned event-rate curve showing the
risk direction), each with a one-line caption giving the dictionary meaning, univariate Harrell's C
and its direction. Masked SOC/HLG/ATC index blocks get block-level figures (top indices by
prevalence and signal). A single compact master catalogue closes the report.

Run:  python src/eda_v2.py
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
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_dictionary import BASELINE, LONG, meaning_baseline  # noqa: E402
from metrics import _c_index_one  # noqa: E402

OUT = ROOT / "reports" / "eda_v2"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.9)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "axes.titleweight": "bold"})
PAL = ["#2E5EAA", "#D1495B", "#7F9A65", "#E29B3A", "#8064A2"]

train = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
t = train["PROGRESSDAY"].to_numpy(float)
e = train["PROGRESS"].to_numpy(int)
n_pat = len(train)

MD = []


def emit(s=""):
    MD.append(s)


def uci(vals):
    v = np.asarray(vals, dtype=float)
    m = ~np.isnan(v)
    if m.sum() < 20 or np.nanstd(v[m]) == 0:
        return np.nan, int(m.sum())
    return _c_index_one(v[m], t[m], e[m]), int(m.sum())


def signal(c):
    return abs(c - 0.5) if not np.isnan(c) else 0.0


def direction(c):
    if np.isnan(c):
        return ""
    return "higher → higher risk" if c > 0.5 else "higher → lower risk"


def fmt_c(c):
    return "—" if np.isnan(c) else f"{c:.3f}"


def graph_categorical(name, vals, labels, fname):
    df = pd.DataFrame({"v": pd.to_numeric(pd.Series(vals), errors="coerce"), "e": e}).dropna()
    cats = sorted(df["v"].dropna().unique())
    if len(cats) < 2 or len(cats) > 12:
        return
    names = [str(labels.get(x, int(x) if float(x).is_integer() else x)) for x in cats]
    n = df.groupby("v")["e"].size().reindex(cats)
    er = df.groupby("v")["e"].mean().reindex(cats)
    if len(cats) == 2:
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        bars = ax.bar(names, er.values * 100, color=[PAL[0], PAL[1]])
        ax.set_ylabel("event rate %"); ax.set_ylim(0, max(100, er.max() * 115))
        for b, nn, r in zip(bars, n, er):
            ax.text(b.get_x() + b.get_width() / 2, r * 100 + 2, f"n={nn}\n{r:.0%}", ha="center", fontsize=8)
        ax.set_title(f"{name} — event rate")
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.0))
        ax1.bar(names, n.values, color=PAL[0])
        ax1.set_title(f"{name} — distribution"); ax1.set_ylabel("patients")
        ax1.tick_params(axis="x", rotation=30)
        ax2.bar(names, er.values * 100, color=PAL[1])
        ax2.set_title(f"{name} — event rate by level"); ax2.set_ylabel("event %")
        ax2.tick_params(axis="x", rotation=30)
        for i, (nn, r) in enumerate(zip(n, er)):
            ax2.text(i, r * 100 + 1, f"{nn}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)


def graph_continuous(name, vals, fname):
    df = pd.DataFrame({"v": pd.to_numeric(pd.Series(vals), errors="coerce"), "e": e}).dropna()
    if df["v"].nunique() < 2:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for ev, lab, col in [(1, "event", PAL[1]), (0, "censored", PAL[2])]:
        sub = df[df["e"] == ev]["v"]
        if len(sub):
            ax1.hist(sub, bins=30, alpha=0.6, color=col, label=lab)
    ax1.set_title(f"{name} — distribution"); ax1.set_xlabel("value"); ax1.legend(fontsize=8)
    try:
        q = pd.qcut(df["v"], q=10, duplicates="drop")
        dec = df.groupby(q, observed=True)["e"].agg(["mean", "size"])
        ax2.plot(range(len(dec)), dec["mean"].values * 100, "o-", color=PAL[1])
        ax2.set_title(f"{name} — event rate by decile"); ax2.set_xlabel("decile (low→high)")
        ax2.set_ylabel("event %"); ax2.set_xticks(range(len(dec)))
    except Exception:
        ax2.set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)


def categorical_table(v, labels):
    """Detail table: per-level counts + event rate with dictionary labels + chi2 p."""
    df = pd.DataFrame({"v": pd.to_numeric(pd.Series(v), errors="coerce"), "e": e}).dropna()
    cats = sorted(df["v"].dropna().unique())
    rows = []
    for x in cats:
        sub = df[df["v"] == x]
        rows.append([str(labels.get(x, int(x) if float(x).is_integer() else x)),
                     f"{len(sub)}", f"{int(sub['e'].sum())}", f"{sub['e'].mean():.1%}"])
    try:
        tab = pd.crosstab(df["v"], df["e"])
        _, p, _, _ = chi2_contingency(tab)
    except Exception:
        p = np.nan
    return (pd.DataFrame(rows, columns=["Level", "n", "events", "event%"]).to_markdown(index=False)
            + f"\n\n(χ² p = {p:.2e})\n")


def continuous_table(v):
    """Detail table: one-row summary stats for a continuous/count variable."""
    df = pd.DataFrame({"v": pd.to_numeric(pd.Series(v), errors="coerce"), "e": e}).dropna()
    s = df["v"]
    row = pd.DataFrame([[f"{len(df)}", f"{int(np.isnan(pd.to_numeric(pd.Series(v), errors='coerce')).sum())}",
                         f"{s.min():.4g}", f"{s.median():.4g}", f"{s.max():.4g}",
                         f"{s.mean():.3f}", f"{s.std():.3f}"]],
                       columns=["n", "missing", "min", "median", "max", "mean", "std"])
    return row.to_markdown(index=False)


def variable(name, meaning, vals, labels, fname):
    v = pd.to_numeric(pd.Series(vals), errors="coerce")
    c, nu = uci(v)
    nuni = v.nunique()
    if 2 <= nuni <= 12:
        graph_categorical(name, v, labels, fname)
    else:
        graph_continuous(name, v, fname)
    emit(f"**{name}** — {meaning} · non-null {nu}, unique {nuni}, "
         f"C = {fmt_c(c)} ({direction(c)}) · signal {signal(c):.3f}")
    emit(f"![{name}](figures/{fname}){{width=100%}}")
    emit("")
    emit(categorical_table(v, labels) if 2 <= nuni <= 12 else continuous_table(v))
    emit("")


def short_meaning(c):
    m = BASELINE.get(c, {}).get("meaning", c)
    return m if len(m) <= 60 else m[:57] + "..."


# ==========================================================================================
emit("# Novartis — Breast Cancer Progression Prediction · EDA (graphs for every variable)\n")
emit(f"**Cohort:** {n_pat} patients (all observational `STUDYTYPE=2`), **{int(e.sum())} progression "
     f"events** ({100 * e.mean():.1f}%). Each variable is graphed with its dictionary meaning and "
     f"univariate Harrell's C (0.5 = no signal; > 0.5 = higher → higher risk).\n")

# ---- outcome ----------------------------------------------------------------------------
from lifelines import KaplanMeierFitter  # noqa: E402
kmf = KaplanMeierFitter()
kmf.fit(t, e)
km_med = kmf.median_survival_time_
emit("## Outcome\n")
fig, ax = plt.subplots(figsize=(6.2, 3.2))
kmf.plot_survival_function(ax=ax, color=PAL[0])
ax.set_title("Progression-free survival (all patients)"); ax.set_xlabel("days"); ax.set_ylabel("PFS")
fig.tight_layout(); fig.savefig(FIG / "km_overall.png"); plt.close(fig)
emit(f"![KM](figures/km_overall.png){{width=100%}}")
emit(f"Kaplan–Meier median PFS = **{km_med:.0f} days**; raw median PROGRESSDAY {np.median(t):.0f} d. "
     f"PROGRESSDAY spans {t.min():.0f}–{t.max():.0f} d.\n")
graph_continuous("PROGRESSDAY", t, "hist_progressday.png")
emit("**PROGRESSDAY** — TARGET time to progression/censoring (shown for reference only).\n")
emit("![hist](figures/hist_progressday.png){width=100%}")

# ---- demographics & disease -------------------------------------------------------------
emit("## Demographics & disease\n")
for c in ["ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEBSL", "META", "LOC", "HISTGRAD",
          "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "STAGEINITDAY"] + [f"METALOC{i}" for i in range(1, 7)]:
    variable(c, meaning_baseline(c).split("  [")[0], train[c], BASELINE.get(c, {}).get("labels", {}),
             f"var_{c.lower()}.png")

# ---- therapy ----------------------------------------------------------------------------
emit("## Baseline therapy (THERAPY1–5)\n")
for c in ["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]:
    variable(c, meaning_baseline(c).split("  [")[0], train[c], BASELINE.get(c, {}).get("labels", {}),
             f"var_{c.lower()}.png")
emit("**THERAPY5** — GnRH analogue (Goserelin) · all-zero in train (active only for STUDYTYPE=1 in "
     "the hidden test); no figure.\n")

# ---- adverse events / history / concomitant meds ---------------------------------------
emit("## Adverse events, medical history & concomitant medication\n")
for c in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "AEACNRIB"]:
    variable(c, meaning_baseline(c).split("  [")[0], train[c], BASELINE.get(c, {}).get("labels", {}),
             f"var_{c.lower()}.png")


def block_figure(block_name, prefix, n_idx, title):
    cols = [c for c in (f"{prefix}{i}" for i in range(1, n_idx + 1)) if c in train.columns]
    prev = (train[cols].fillna(0) > 0).sum().sort_values(ascending=False).head(15)
    sig = {c: signal(uci(pd.to_numeric(train[c], errors="coerce"))[0]) for c in prev.index}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.2))
    ax1.barh(prev.index[::-1], prev.values[::-1], color=PAL[0])
    ax1.set_title(f"{title} — patients affected (top 15)"); ax1.set_xlabel("patients")
    ax2.barh(prev.index[::-1], [sig[c] for c in prev.index[::-1]], color=PAL[1])
    ax2.set_title(f"{title} — univariate signal (top 15)"); ax2.set_xlabel("|C−0.5|")
    fig.tight_layout(); fig.savefig(FIG / f"block_{block_name}.png"); plt.close(fig)
    emit(f"![{title}](figures/block_{block_name}.png){{width=100%}}")


block_figure("sae", "SAESOC_", 17, "SAE system organ classes")
block_figure("ctc", "CTCSOC_", 17, "CTCAE grade≥3 SOC")
block_figure("mh", "MHSOC_", 24, "medical-history SOC")
block_figure("cm", "CMATC_", 70, "concomitant-med ATC")

# ---- longitudinal tables ---------------------------------------------------------------
emit("## Longitudinal tables (per-patient baseline value)\n")
LONG_TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
for tabname in LONG_TABLES:
    df = pd.read_csv(ROOT / "data" / "train" / f"{tabname}.csv", low_memory=False)
    n_sub = df["USUBJID"].nunique()
    emit(f"### `{tabname}` — {n_sub} patients, {len(df)} records ({len(df) / n_sub:.1f}/patient)\n")
    for c in df.columns:
        if c == "USUBJID":
            continue
        meta = LONG[tabname].get(c, {})
        daycol = next((k for k in df.columns if k.endswith("DAY")), None)
        first = (df.sort_values(daycol).groupby("USUBJID")[c].first()
                 if daycol else df.groupby("USUBJID")[c].first())
        base = first.reindex(train["USUBJID"])
        variable(f"{tabname}.{c}", meta.get("meaning", c), base, meta.get("labels", {}),
                 f"var_{tabname.lower()}_{c.lower()}.png")

# ---- master catalogue (compact) --------------------------------------------------------
emit("## Master catalogue (every baseline column, compact)\n")
NAMED = [c for c in BASELINE if c in train.columns and not (
    c.startswith(("SAESOC", "SAEHLG", "CTCSOC", "CTCHLG", "MHSOC", "MHHLG", "CMATC")))]
rows = []
for c in NAMED:
    v = pd.to_numeric(train[c], errors="coerce")
    c_idx, nu = uci(v)
    rows.append([c, short_meaning(c), f"{int(v.notna().sum())}", f"{v.nunique():.0f}",
                 fmt_c(c_idx), f"{signal(c_idx):.3f}"])
dfr = pd.DataFrame(rows, columns=["Variable", "Meaning", "n", "unique", "C", "signal"])
dfr = dfr.sort_values("signal", ascending=False)
emit(dfr.to_markdown(index=False))
emit("")

report = "\n".join(MD)
# normalize: guarantee a blank line before every heading and image (emit() callers are
# inconsistent about trailing newlines, which otherwise makes pandoc escape '##' as literal text)
import re as _re
report = _re.sub(r"\n(?=#{1,6} )", "\n\n", report)
report = _re.sub(r"\n(?=!\[)", "\n\n", report)
(OUT / "EDA_V2.md").write_text(report)
(OUT / "summary.json").write_text(json.dumps({
    "n_patients": n_pat, "n_events": int(e.sum()), "event_rate": float(e.mean()),
    "km_median_pfs": float(km_med),
}, indent=1))
print(f"wrote EDA_V2.md ({len(report):,} chars), {len(rows)} catalogue rows, "
      f"{len(list(FIG.glob('*.png')))} figures")
