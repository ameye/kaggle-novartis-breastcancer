"""Dictionary-annotated EDA v2 — every baseline and longitudinal variable examined in detail.

For every baseline column: meaning (from the official data dictionary), missingness, cardinality,
distribution, univariate Harrell's C (direction + strength) and, for categoricals, event rate per
level with a chi2 p-value. For every longitudinal table: coverage, per-variable distribution, and
per-patient baseline-value univariate signal. Writes a self-contained markdown report plus figures.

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

from data_dictionary import BASELINE, LONG, meaning_baseline, meaning_long  # noqa: E402
from metrics import _c_index_one  # noqa: E402

OUT = ROOT / "reports" / "eda_v2"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 150, "axes.titleweight": "bold"})
PAL = ["#2E5EAA", "#D1495B", "#7F9A65", "#E29B3A", "#8064A2"]

train = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
t = train["PROGRESSDAY"].to_numpy(float)
e = train["PROGRESS"].to_numpy(int)
n_pat = len(train)

MD = []  # markdown lines


def emit(s=""):
    MD.append(s)


def uci(vals, direction=True):
    """Univariate Harrell's C for a score array vs the outcome. Returns (C, n_used)."""
    v = np.asarray(vals, dtype=float)
    m = ~np.isnan(v)
    if m.sum() < 20 or np.nanstd(v[m]) == 0:
        return np.nan, int(m.sum())
    return _c_index_one(v[m], t[m], e[m]), int(m.sum())


def signal(c):
    return abs(c - 0.5) if not np.isnan(c) else 0.0


def event_rate_by_cat(vals):
    df = pd.DataFrame({"v": np.asarray(vals), "e": e}).dropna()
    if df["v"].nunique() < 2 or df["v"].nunique() > 20:
        return None
    out = df.groupby("v")["e"].agg(["count", "sum"])
    out.columns = ["n", "events"]
    out["rate"] = out["events"] / out["n"]
    # chi2 test on the v x e table
    try:
        tab = pd.crosstab(df["v"], df["e"])
        _, p, _, _ = chi2_contingency(tab)
    except Exception:
        p = np.nan
    return out, p


def fmt_ci(v):
    if np.isnan(v):
        return "—"
    return f"{v:.4f}"


# ============================================================================================
emit("# Novartis — Breast Cancer Progression Prediction · EDA v2 (dictionary-annotated)\n")
emit(f"**Train cohort:** {n_pat} patients (all `STUDYTYPE=2`, observational), "
     f"**{int(e.sum())} progression events** ({100 * e.mean():.1f}%), "
     f"**median PFS {np.nanmedian(t):.0f} days**. Every variable below is annotated with its "
     f"meaning and value labels from the official data dictionary.\n")
emit("> Reading the signal columns: **C** = univariate Harrell's C (0.5 = no signal; "
     "> 0.5 = higher value → higher progression risk, < 0.5 = protective). "
     "**signal** = |C − 0.5| (discriminative strength regardless of direction).\n")

# ---- 1. Outcome ---------------------------------------------------------------------------
emit("## 1 · Outcome (PROGRESS, PROGRESSDAY)\n")
emit(f"`PROGRESS` — {meaning_baseline('PROGRESS')} · {int(e.sum())} events / {n_pat} = "
     f"{e.mean():.1%}. `PROGRESSDAY` — {meaning_baseline('PROGRESSDAY')} · min {t.min():.0f}, "
     f"median {np.median(t):.0f}, max {t.max():.0f} days.\n")

# KM curve
from lifelines import KaplanMeierFitter  # noqa: E402
kmf = KaplanMeierFitter()
kmf.fit(t, e, label="all patients")
km_med = kmf.median_survival_time_
fig, ax = plt.subplots(figsize=(7, 4))
kmf.plot_survival_function(ax=ax, color=PAL[0])
ax.set_title("Progression-free survival (all train patients)")
ax.set_xlabel("days"); ax.set_ylabel("PFS probability")
fig.tight_layout(); fig.savefig(FIG / "km_overall.png"); plt.close(fig)
emit(f"![Overall PFS](figures/km_overall.png)\n")
emit(f"**Kaplan–Meier median PFS = {km_med:.0f} days** (raw median `PROGRESSDAY`, including censored "
     f"follow-up, is {np.median(t):.0f} days).\n")

# ---- 2. Demographics & disease ------------------------------------------------------------
DEMO = ["ETHNIC", "MENOSTAT", "AGEGROUP"]
DISEASE = ["STAGEINIT", "STAGEINITDAY", "STAGEBSL", "META", "LOC",
           "HISTGRAD", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3"] + [f"METALOC{i}" for i in range(1, 7)]

emit("## 2 · Demographics & disease\n")
for i, (cols, title) in enumerate([(DEMO, "demographics"), (DISEASE, "disease / stage / receptors")], 1):
    emit(f"### 2.{i} · {title}\n")
    rows = []
    for c in cols:
        v = pd.to_numeric(train[c], errors="coerce")
        c_idx, nu = uci(v)
        rows.append([c, meaning_baseline(c), f"{int(v.notna().sum())} ({100*v.isna().mean():.1f}% miss)",
                     f"{v.nunique():.0f}", fmt_ci(c_idx), f"{signal(c_idx):.3f}"])
    dfr = pd.DataFrame(rows, columns=["Variable", "Meaning", "Non-null", "Unique", "C", "signal"])
    dfr = dfr.sort_values("signal", ascending=False)
    emit(dfr.to_markdown(index=False))
    emit("")

    # distribution + event-rate detail for the categoricals
    for c in cols:
        v = pd.to_numeric(train[c], errors="coerce")
        er = event_rate_by_cat(v)
        if er is not None and er[0].shape[0] <= 12:
            tab, p = er
            labs = BASELINE.get(c, {}).get("labels", {})
            d = tab.copy()
            d.index = [labs.get(i, i) for i in d.index]
            d["rate"] = (d["rate"] * 100).round(1)
            d.columns = ["n", "events", "event%"]
            emit(f"**{c}** — {meaning_baseline(c)}  (χ² p = {p:.2e})\n")
            emit(d.to_markdown(index=True))
            emit("")

# KM by stage & histgrade
for c, title in [("STAGEBSL", "baseline AJCC stage"), ("HISTGRAD", "histological grade")]:
    fig, ax = plt.subplots(figsize=(7, 4))
    v = pd.to_numeric(train[c], errors="coerce")
    labs = BASELINE[c].get("labels", {})
    for val in sorted(v.dropna().unique()):
        m = (v == val).to_numpy()
        if m.sum() < 15:
            continue
        kmf.fit(t[m], e[m], label=str(labs.get(val, val)))
        kmf.plot_survival_function(ax=ax)
    ax.set_title(f"PFS by {title}"); ax.set_xlabel("days"); ax.set_ylabel("PFS probability")
    fig.tight_layout(); fig.savefig(FIG / f"km_{c.lower()}.png"); plt.close(fig)
    emit(f"![PFS by {title}](figures/km_{c.lower()}.png)\n")

# ---- 3. Therapy --------------------------------------------------------------------------
emit("## 3 · Baseline combination therapy (THERAPY1–5)\n")
rows = []
for c in [f"THERAPY{i}" for i in range(1, 6)]:
    v = pd.to_numeric(train[c], errors="coerce")
    c_idx, nu = uci(v)
    er = event_rate_by_cat(v)
    er_txt = ""
    if er is not None:
        tab, p = er
        er_txt = "; ".join(f"{int(k)}: {v:.0%}" for k, v in tab["rate"].items()) + f" (χ² p={p:.1e})"
    rows.append([c, meaning_baseline(c), f"{int(v.sum())} ({v.mean():.1%})", fmt_ci(c_idx), er_txt])
emit(pd.DataFrame(rows, columns=["Variable", "Meaning", "Prevalence", "C", "event rate by value"])
     .to_markdown(index=False))
emit("")

# ---- 4. Adverse events & history ---------------------------------------------------------
emit("## 4 · Adverse events & medical history (SAE / CTC / MH)\n")
AE = [("SAECOUNT", "SAESOC_", 17, "SAEHLG_", 41),
      ("CTCCOUNT", "CTCSOC_", 17, "CTCHLG_", 25),
      ("MHCOUNT", "MHSOC_", 24, "MHHLG_", 72)]
for tot, soc_p, soc_n, hlg_p, hlg_n in AE:
    v = pd.to_numeric(train[tot], errors="coerce")
    c_idx, nu = uci(v)
    soc = [c for c in (f"{soc_p}{i}" for i in range(1, soc_n + 1)) if c in train.columns]
    hlg = [c for c in (f"{hlg_p}{i}" for i in range(1, hlg_n + 1)) if c in train.columns]
    soc_prev = (train[soc].fillna(0) > 0).sum(axis=1)
    emit(f"### {tot} — {meaning_baseline(tot)}\n")
    emit(f"mean {v.mean():.2f}, median {v.median():.0f}, max {v.max():.0f}, "
         f"{100 * v.isna().mean():.1f}% missing, univariate C = {fmt_ci(c_idx)} "
         f"(signal {signal(c_idx):.3f}); patients with ≥1 coded SOC: {int((soc_prev > 0).sum())}.\n")
    # top SOC/HLG by prevalence and by signal
    top_soc = train[soc].sum().sort_values(ascending=False)
    top_hlg = train[hlg].sum().sort_values(ascending=False)
    sig_soc = {c: signal(uci(pd.to_numeric(train[c], errors="coerce"))[0]) for c in soc}
    sig_hlg = {c: signal(uci(pd.to_numeric(train[c], errors="coerce"))[0]) for c in hlg}
    emit("**Most prevalent SOC** (patients affected): "
         + ", ".join(f"{c} ({int(v)})" for c, v in top_soc.head(6).items()) + "\n")
    emit("**Highest-signal SOC** (univariate): "
         + ", ".join(f"{c} ({sig_soc[c]:.3f})" for c in sorted(sig_soc, key=sig_soc.get, reverse=True)[:6]) + "\n")
    emit("**Highest-signal HLG** (univariate): "
         + ", ".join(f"{c} ({sig_hlg[c]:.3f})" for c in sorted(sig_hlg, key=sig_hlg.get, reverse=True)[:8]) + "\n")

# ---- 5. Concomitant medication -----------------------------------------------------------
emit("## 5 · Concomitant medication (CM)\n")
v = pd.to_numeric(train["CMCOUNT"], errors="coerce")
c_idx, nu = uci(v)
atc = [c for c in (f"CMATC_{i}" for i in range(1, 71)) if c in train.columns]
emit(f"`CMCOUNT` — {meaning_baseline('CMCOUNT')} · mean {v.mean():.2f}, median {v.median():.0f}, "
     f"max {v.max():.0f}, C = {fmt_ci(c_idx)} (signal {signal(c_idx):.3f}).\n")
top_atc = train[atc].sum().sort_values(ascending=False)
sig_atc = {c: signal(uci(pd.to_numeric(train[c], errors="coerce"))[0]) for c in atc}
emit("**Most prevalent ATC** (patients): " + ", ".join(f"{c} ({int(v)})" for c, v in top_atc.head(8).items()) + "\n")
emit("**Highest-signal ATC**: " + ", ".join(f"{c} ({sig_atc[c]:.3f})" for c in sorted(sig_atc, key=sig_atc.get, reverse=True)[:8]) + "\n")

# ---- 6. Longitudinal tables --------------------------------------------------------------
emit("## 6 · Longitudinal tables\n")
LONG_TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
for tabname in LONG_TABLES:
    df = pd.read_csv(ROOT / "data" / "train" / f"{tabname}.csv", low_memory=False)
    n_rec = len(df)
    n_sub = df["USUBJID"].nunique()
    emit(f"### 6.{LONG_TABLES.index(tabname)} · `{tabname}` — {n_sub} patients, {n_rec} records "
         f"(mean {n_rec / n_sub:.1f}/patient)\n")
    rows = []
    for c in df.columns:
        if c == "USUBJID":
            continue
        meta = LONG[tabname].get(c, {})
        v = pd.to_numeric(df[c], errors="coerce")
        # per-patient baseline value (first record) for univariate signal
        first = df.sort_values(df.columns[1] if len(df.columns) > 1 else df.columns[0]).groupby("USUBJID")[c].first()
        base = first.reindex(train["USUBJID"])
        c_idx, nu = uci(base)
        rows.append([c, meaning_long(tabname, c), f"{v.notna().sum()} / {n_rec}",
                     f"{v.nunique():.0f}", f"{v.min():.0f}–{v.median():.0f}–{v.max():.0f}"
                     if v.notna().sum() else "—", fmt_ci(c_idx), f"{signal(c_idx):.3f}"])
    dfr = pd.DataFrame(rows, columns=["Column", "Meaning", "Non-null", "Unique", "range (min–med–max)", "C", "signal"])
    emit(dfr.to_markdown(index=False))
    emit("")

# ---- 7. Master catalogue -----------------------------------------------------------------
emit("## 7 · Master variable catalogue (every baseline column)\n")
emit("Every `train.csv` column with its dictionary meaning, missingness, cardinality, univariate "
     "signal. Indexed SOC/HLG/ATC blocks are summarised above (§4–§5) and not repeated row-by-row.\n")
NAMED = [c for c in BASELINE if c in train.columns and not (
    c.startswith(("SAESOC", "SAEHLG", "CTCSOC", "CTCHLG", "MHSOC", "MHHLG", "CMATC")))]
rows = []
for c in NAMED:
    v = pd.to_numeric(train[c], errors="coerce")
    c_idx, nu = uci(v)
    rows.append([c, meaning_baseline(c).split("  [")[0], f"{int(v.notna().sum())}",
                 f"{100*v.isna().mean():.1f}%", f"{v.nunique():.0f}", fmt_ci(c_idx), f"{signal(c_idx):.3f}"])
dfr = pd.DataFrame(rows, columns=["Variable", "Meaning", "n", "% missing", "unique", "C", "signal"])
dfr = dfr.sort_values("signal", ascending=False)
emit(dfr.to_markdown(index=False))
emit("")

report = "\n".join(MD)
(OUT / "EDA_V2.md").write_text(report)
(OUT / "summary.json").write_text(json.dumps({
    "n_patients": n_pat, "n_events": int(e.sum()), "event_rate": float(e.mean()),
    "median_pfs": float(np.median(t)),
}, indent=1))
print(f"wrote {OUT/'EDA_V2.md'} ({len(report):,} chars, {len(MD)} lines), {len(rows)} catalogue rows")
