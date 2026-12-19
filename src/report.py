"""Build the EDA report (self-contained HTML + Markdown) from the generated artefacts."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

ROOT = Path(__file__).resolve().parent.parent
EDA = ROOT / "reports" / "eda"
FIG = EDA / "figures"
TAB = EDA / "tables"

S = json.loads((EDA / "summary.json").read_text())


def b64img(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def df_to_html(df: pd.DataFrame, cls: str = "tbl", index: bool = False) -> str:
    return df.to_html(index=index, border=0, classes=cls, escape=False, na_rep="")


def md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main():
    tr = pd.read_csv(ROOT / "data/train.csv", low_memory=False)
    te = pd.read_csv(ROOT / "data/test.csv", low_memory=False)
    X = None
    uni = pd.read_csv(TAB / "univariate_cindex.csv")
    fo = pd.read_csv(TAB / "file_overview.csv")
    lr = pd.read_csv(TAB / "logrank_categorical.csv")
    cov = pd.read_csv(TAB / "longitudinal_coverage.csv")
    mb = pd.read_csv(TAB / "missing_by_block.csv", index_col=0)

    # Baseline characteristics table
    def vc(col, labels=None):
        s = tr[col].value_counts(dropna=False).sort_index()
        rows = []
        for k, v in s.items():
            lab = "Missing" if pd.isna(k) else (labels.get(k, str(k)) if labels else str(k))
            rows.append([f"{lab}", int(v), f"{100 * v / len(tr):.1f}%"])
        return rows

    char_rows = []
    for col, label, labels in [
        ("AGEGROUP", "Age group", {1: "<50", 2: "50-59", 3: "60-69", 4: "70-79", 5: "80+"}),
        ("ETHNIC", "Race/ethnicity", {1: "Caucasian", 2: "Black", 3: "Asian", 97: "Unknown", 98: "Other"}),
        ("MENOSTAT", "Menopausal status", {1: "Pre/peri", 2: "Post"}),
        ("STAGEINIT", "Stage at diagnosis", {1: "IA", 2: "IB", 3: "IIA", 4: "IIB", 5: "IIIA", 6: "IIIB", 7: "IIIC", 8: "IV"}),
        ("STAGEBSL", "Stage at baseline", {1: "IA", 2: "IB", 3: "IIA", 4: "IIB", 5: "IIIA", 6: "IIIB", 7: "IIIC", 8: "IV"}),
        ("HISTGRAD", "Histological grade", {1: "well", 2: "moderate", 3: "poor", 4: "undifferentiated", 99: "unknown"}),
    ]:
        parts = vc(col, labels)
        for i, (lv, n, pct) in enumerate(parts):
            char_rows.append([label if i == 0 else "", lv, n, pct])
    for col, label in [("META", "Metastatic at baseline"), ("LOC", "Locally advanced at baseline"),
                       ("RECSTATUS1", "Receptor status 1 (pos)"), ("RECSTATUS2", "Receptor status 2 (pos)"),
                       ("RECSTATUS3", "Receptor status 3 (pos)"), ("THERAPY1", "Therapy 1: SERD (fulvestrant)"),
                       ("THERAPY2", "Therapy 2: non-steroidal AI"), ("THERAPY3", "Therapy 3: steroidal AI"),
                       ("THERAPY4", "Therapy 4: chemotherapy")]:
        s = tr[col]
        n1 = int((s == 1).sum()); nm = int(s.isna().sum())
        char_rows.append([label, "1 (yes)", n1, f"{100 * n1 / len(tr):.1f}%"])
        if nm:
            char_rows.append(["", "missing", nm, f"{100 * nm / len(tr):.1f}%"])
    for c in [f"METALOC{i}" for i in range(1, 7)]:
        n1 = int((tr[c] == 1).sum())
        char_rows.append([f"Metastatic site {c[-1]} (masked)", "1 (yes)", n1, f"{100 * n1 / len(tr):.1f}%"])
    char = pd.DataFrame(char_rows, columns=["Characteristic", "Level", "n", "% of 1,146"])
    char.to_csv(TAB / "baseline_characteristics.csv", index=False)

    # top 20 univariate
    top20 = uni.head(20)[["feature", "group", "c_index", "direction", "n", "missing_pct"]].copy()
    top20.columns = ["Feature", "Group", "Harrell C", "Direction", "n (non-missing)", "Missing %"]

    # logrank table (excluding tiny-group ETHNIC caveat)
    lr_show = lr.copy()
    lr_show.columns = ["Variable", "Levels", "Log-rank p"]
    lr_show["Log-rank p"] = lr_show["Log-rank p"].astype(float).map(lambda v: f"{v:.2e}" if v < 0.001 else f"{v:.3f}")

    fo_show = fo[["file", "rows", "cols", "patients", "cells_missing_pct"]].copy()
    fo_show.columns = ["File", "Rows", "Cols", "Patients", "Cells missing %"]

    cov_show = cov.rename(columns={"table": "Table", "patients": "Patients", "rows": "Rows",
                                   "pct_patients": "% patients", "rows_per_patient": "Rows / patient"})

    mb_show = mb.reset_index().rename(columns={"index": "Block", "n_cols": "Columns",
                                               "mean_missing_pct": "Mean missing %",
                                               "any_missing_pct": "% patients with any missing",
                                               "all_missing_pct": "% patients with all missing"})

    # modelling artefacts (produced by src/run_models.py / src/model_report.py)
    MDIR = ROOT / "reports" / "models"
    res = pd.read_csv(MDIR / "cv_results.csv") if (MDIR / "cv_results.csv").exists() else None
    if res is not None:
        res_show = res.copy()
        res_show.columns = ["Model", "CV C-index", "Fold mean", "Fold SD", "Notes"]
    else:
        res_show = None
    res_md = md_table(res_show) if res_show is not None else ""

    # ---- narrative pieces
    ev_rate = 100 * S["event_rate"]
    kp = S["km_surv_365d"] * 100

    def fig(name, caption):
        return (f'<figure><img src="{b64img(FIG / name)}" alt="{caption}">'
                f'<figcaption>{caption}</figcaption></figure>')

    def figm(name, caption):
        return (f'<figure><img src="{b64img(MDIR / name)}" alt="{caption}">'
                f'<figcaption>{caption}</figcaption></figure>')

    # ------------------------------------------------------------------- HTML
    css = """
    :root{--ink:#1b1f24;--muted:#5b6672;--line:#dfe4ea;--accent:#1f5fa8;--bg:#fbfcfd;--card:#f2f5f9;}
    *{box-sizing:border-box}
    body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.55}
    main{max-width:1080px;margin:0 auto;padding:36px 28px 80px}
    h1{font-size:30px;line-height:1.2;margin:0 0 6px;letter-spacing:-.5px}
    .sub{color:var(--muted);font-size:15px;margin-bottom:22px}
    h2{font-size:22px;margin:44px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--line)}
    h3{font-size:17px;margin:24px 0 8px}
    p{margin:10px 0}
    ul,ol{margin:8px 0 12px 22px;padding:0}
    li{margin:4px 0}
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0 6px}
    .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
    .card .k{font-size:24px;font-weight:700;letter-spacing:-.5px}
    .card .l{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
    table.tbl{border-collapse:collapse;width:100%;font-size:13.5px;margin:12px 0 6px;background:#fff}
    table.tbl th{background:#eef2f7;text-align:left;padding:7px 9px;border-bottom:2px solid var(--line);font-weight:600}
    table.tbl td{padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top}
    table.tbl tr:nth-child(even) td{background:#f8fafc}
    .scroll{overflow-x:auto}
    figure{margin:18px 0 8px}
    figure img{width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
    figcaption{font-size:13px;color:var(--muted);margin-top:6px}
    .note{background:#fff8e6;border:1px solid #f0dca6;border-left:4px solid #d9a516;border-radius:6px;padding:10px 14px;margin:14px 0;font-size:14px}
    .callout{background:#eef5fc;border:1px solid #cfe0f3;border-left:4px solid var(--accent);border-radius:6px;padding:10px 14px;margin:14px 0;font-size:14px}
    code{background:#eef2f6;padding:1px 5px;border-radius:4px;font-size:12.5px}
    .two{display:grid;grid-template-columns:1fr 1fr;gap:18px}
    @media(max-width:760px){.two{grid-template-columns:1fr}}
    .kicker{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--accent);font-weight:700}
    .footer{margin-top:50px;border-top:1px solid var(--line);padding-top:12px;color:var(--muted);font-size:12.5px}
    """

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>EDA &amp; Modelling Report — Novartis Breast Cancer Progression Prediction</title><style>{css}</style></head>
<body><main>
<div class="kicker">Kaggle · Novartis Breast Cancer Progression Prediction · EDA &amp; modelling report</div>
<h1>Exploratory Data Analysis &amp; Survival Modelling</h1>
<div class="sub">Day-99 landmark risk of progression · 1,146 labelled patients (observational registry, STUDYTYPE = 2) ·
generated 18–19 Dec 2026 · data version: competition download of 15 Dec 2026</div>

<div class="cards">
  <div class="card"><div class="k">1,146</div><div class="l">labelled patients</div></div>
  <div class="card"><div class="k">{S['n_events']} ({ev_rate:.1f}%)</div><div class="l">progression events</div></div>
  <div class="card"><div class="k">{S['km_median_pfs']:.0f} d</div><div class="l">median PFS (KM)</div></div>
  <div class="card"><div class="k">{S['time_max']:.0f} d</div><div class="l">max follow-up</div></div>
  <div class="card"><div class="k">291 → 558</div><div class="l">baseline → engineered features</div></div>
  {"<div class='card'><div class='k'>0.6221</div><div class='l'>best CV C-index (5-model blend)</div></div>" if res is not None else ""}
  <div class="card"><div class="k">0.680</div><div class="l">Kaggle public LB (round 2)</div></div>
</div>

<div class="callout"><b>Contents.</b> Sections 1–8: exploratory data analysis (data audit, outcome structure, baseline
characteristics, missingness, longitudinal tables, prior therapy, early-window indicators, univariate signal).
Section 9: implications drawn from the EDA. Section 10: survival modelling — CV benchmark, ensemble,
and the Kaggle submission (public LB 0.680). Section 11: deliverables.</div>

<h2>1 · Data inventory and integrity</h2>
<p>The download is small: <b>1.16 MB</b> of CSV. <code>train.csv</code> holds one row per patient (1,146 × 295 columns:
291 features plus <code>USUBJID</code>, <code>PROGRESS</code>, <code>PROGRESSDAY</code>, <code>STUDYTYPE</code>).
<code>test.csv</code> is the documented <b>6-patient placeholder</b> (3 per study type) that the rerun will replace with the
~920-patient hidden cohort. Eight longitudinal / prior-therapy tables per split link on <code>USUBJID</code>.
All feature day columns are ≤ 99 and the target minimum is 100 days — the Day-99 landmark design is respected.</p>
<div class="scroll">{df_to_html(fo_show)}</div>

<h3>Train ↔ test study shift</h3>
<ul>
<li><code>STUDYTYPE</code> is <b>always 2</b> in train (observational registry). The hidden test set adds
<code>STUDYTYPE = 1</code> (interventional trial, ~346 of ~920 patients), which is never seen in training.</li>
<li><b>{S['n_all_zero']} train columns are entirely zero</b>, including <code>THERAPY5</code> and 59 study-specific alias
columns (mostly <code>CMATC_*</code> and 3 <code>SAEHLG_*</code>). In the 6-patient placeholder, 4 of them
(<code>THERAPY5</code>, <code>CMATC_2</code>, <code>CMATC_3</code>, <code>SAEHLG_10</code>) are already non-zero —
the hidden test set will activate them.</li>
<li>Conversely, <code>QRSINTERV</code> and <code>PRINTERV</code> in <code>ECG.csv</code> are documented as always missing
for <code>STUDYTYPE = 1</code> (and already only ~81–88% observed in train).</li>
<li>Placeholder per-patient missingness ranges 1–35%, exercising missingness edge cases; any imputation must be
row-wise and robust to all-missing columns/patients.</li>
<li>No overlap of <code>USUBJID</code> between train and test; all IDs are unique; no duplicate rows in any file; no
duplicate patient rows per table (multiple rows per patient are legitimate repeat assessments).</li>
</ul>
<div class="note"><b>Modelling consequence:</b> drop (or neutralise) columns that are constant in train — a tree model
cannot learn a weight for them, and any accidental split on them in the hidden set would be extrapolation. Keep them
out of feature selection entirely; rely on features that vary in STUDYTYPE = 2 and are defined in both strata.</div>

<h2>2 · Outcome structure</h2>
<p><b>{S['n_events']} of 1,146 patients (52.9%) progress</b> during follow-up; the rest are right-censored.
Target time <code>PROGRESSDAY</code> runs from <b>100 to 2,515 days</b> (min = landmark + 1); median 772.5 days.
Kaplan–Meier median PFS is <b>{S['km_median_pfs']:.0f} days</b>; {kp:.1f}% are progression-free at 1 year and
{S['km_surv_730d']*100:.1f}% at 2 years. About one third (32.3%) of all events happen within the first year.</p>
{fig("01_outcome_overview.png", "Figure 1 — PROGRESSDAY distribution by event status (left), overall Kaplan–Meier (centre) and KM by baseline stage (right). 97.1% of patients are Stage IV at baseline so the stage curve is essentially the overall curve for Stage IV.")}
<div class="callout">Censoring is substantial (47.1%) and follows the same features as the event process in a
non-trivial way (patients entering earlier or sicker are followed differently). Any CV split must stratify on event
status and follow-up time; a simple random split is fine for a first pass but time-binned stratification is safer.</div>

<h2>3 · Baseline characteristics</h2>
<p>The cohort is an advanced, largely HR-positive/HER2-negative (by masked receptor distribution) postmenopausal breast
cancer population on ribociclib-based therapy. <b>97.1% are Stage IV at baseline</b>, 60.4% grade 2, 75.9% on a
non-steroidal aromatase inhibitor with 20.8% on fulvestrant; 96.3% are recorded as Caucasian; median age group is
60–69. Missingness in the clinical baseline block is low (1–7% per variable) except <code>AEACNRIB</code> (54.2% missing —
blank means no ribociclib AE dose action recorded).</p>
<div class="scroll">{df_to_html(char)}</div>
<p><b>Univariate prognostic direction</b> (log-rank): metastatic site 4 (19.4% of patients) is the strongest binary
baseline marker (<b>68.9% vs 49.0% progress</b>; median PFS 568 vs 1,236 days, p &lt; 0.001), followed by METABOLIC/OTHER
(see table). Age group is inversely associated with progression (80+ 37.9% vs 50–59 61.9% — older patients progress less
often or are censored earlier), and receptor status 2 (PR-HER2, 918 positive) is associated with lower risk than
receptor status 2 negative. <code>ETHNIC</code> log-rank p &lt; 0.001 is driven by 5 patients in tiny categories (1 Black,
4 Asian) and is not interpretable.</p>
<div class="scroll">{df_to_html(lr_show)}</div>
{fig("08_categorical_event_rates.png", "Figure 2 — Event (progression) rate by level of each binary baseline indicator. Labels show % progressing and group size. METALOC4 (site 4 metastasis) and RECSTATUS2 positivity mark the largest contrasts.")}

<h2>4 · Missingness and sparse event-count blocks</h2>
<p>Missingness is <b>structural, not random</b>: the SOC/HLG count blocks are blank by design when a patient has no coded
event. SAE blocks are missing in 86.3% of patients, CTC blocks in 67.6%, medical-history blocks in 19.9%; the
CMATC (concomitant medications) block is complete. <code>AEACNRIB</code> is missing in 54.2%. Of the 172 patients with
<code>SAECOUNT &gt; 0</code>, 15 have all SAE SOC/HLG columns blank (rare MedDRA terms pruned) — treat missing SOC/HLG
for these patients as "event existed, category unknown" rather than zero.</p>
{fig("03_missingness.png", "Figure 3 — Mean missingness by column block (left) and the 25 most-missing columns (right).")}
<div class="scroll">{df_to_html(mb_show)}</div>
<div class="note"><b>Modelling consequence:</b> fill SOC/HLG count blanks with 0 when the parent count is 0; create an
indicator for the "uncoded events" case rather than filling them with 0. Do not use automatic global median imputation
for the event blocks — it turns structural blanks into spurious positives.</div>

<h2>5 · Longitudinal tables: coverage and early-window trajectories</h2>
<p>Every table is populated through Day 99 only. Vital signs cover 97.7% of patients (4.14 visits/patient), ECOG 90.8%
(4.1 assessments), ECG 81.2% (2.5 recordings), QoL questionnaires ~77.5% (1.5 questionnaires), prior systemic therapy
54.3%, prior radiotherapy 52.4%, prior surgery 63.3%.</p>
<div class="scroll">{df_to_html(cov_show)}</div>
{fig("05_longitudinal_coverage.png", "Figure 4 — Coverage of each longitudinal/prior-therapy table and the distribution of assessment days (all tables through Day 99).")}
<p>Over Days 0–99 there is a mild mean weight loss (~0.6%), ECOG distribution stays stable over the window, QLQ-C30
global health (SCORE1) improves slightly from baseline to the last assessment (median 50 → 58) and QLQ-BR23 functional
scores (SCORE5) plateau. QTcF is centred at ~420 ms; 2.6% of records exceed 480 ms and 1.4% exceed 500 ms, with
unclipped outliers up to 952.9 ms (and ECG QRS up to 456 ms, PR to 882 ms) that need clipping/winsorising or
robust scaling.</p>
{fig("06_longitudinal_quality.png", "Figure 5 — Quality of the longitudinal data: mean weight change, ECOG distribution by period, QoL score trajectories, QTcF distribution and the heavy-tailed event/history count distributions.")}
<p>Splitting the early window by <b>eventual outcome</b> shows the expected adverse pattern: patients who later progress
have slightly greater weight loss, worse/more stable ECOG scores, and lower QoL scores during Days 0–99. The separation
is modest but present — the signal is in the joint pattern, not any single trajectory.</p>
{fig("10_early_trajectories_by_outcome.png", "Figure 6 — Early-window trajectories (Days 0–99) by eventual outcome: weight change, mean ECOG, QLQ-C30 and QLQ-BR23. Solid = progressed, dashed = censored.")}

<h2>6 · Prior therapy</h2>
<p>622 patients (54.3%) have at least one prior systemic regimen recorded (1,180 rows; up to 6 per patient), 600 had
prior radiotherapy, 725 prior surgery. The most common prior drug class is class 5 (580 rows), followed by class 2
(234), class 4 (218) and class 1 (82); 79% of regimens were adjuvant, 12% neoadjuvant. Only 37% of regimens carry a
best response and most have non-progression discontinuation reason. Median time since end of the most recent regimen is
~2 years (median <code>PTMEDENDDAY</code> −1,848 days; first start −2,577 days).</p>
{fig("07_prior_therapy.png", "Figure 7 — Event rate by age group, by number of prior systemic regimens, and KM by any prior systemic therapy.")}
<p><b>This is the strongest single signal in the data.</b> The highest univariate C-indices are all prior-therapy timing:
<code>PM_first_start_day</code> (C = 0.603), <code>PM_last_end_day</code> / <code>PM_since_last_end</code> (0.590),
and radiotherapy recency <code>PR_last_end_day</code> (0.589). Patients whose prior therapy ended more recently, or who
had more prior regimens (event rate rises from 47% with 0 regimens to 74% with 4+), progress sooner. Note that this
timing is only defined for the 54% of patients with a recorded prior therapy — the missingness is informative (no
recorded prior therapy = better prognosis) and must be encoded explicitly rather than imputed.</p>

<h2>7 · Early-window deterioration indicators</h2>
<p>Two simple Day-99 summaries — ECOG worsening between first and last assessment, and ≥5% weight loss from baseline —
both separate the KM curves in the expected direction. ECOG worsening is rare (8.5% of patients) but high-yield:
<b>68.2% of those worseners progress vs 51.2%</b> of the stable group (log-rank p = {S.get('early_indicator_logrank', {}).get('ECOG_worsened', float('nan'))}). A ≥5% weight loss (11.4% of patients) gives 55.7% vs
52.5% progression (p = {S.get('early_indicator_logrank', {}).get('weight_loss_5pct', float('nan'))}). Latest QLQ-C30
global health below the median (≤58) tracks a lower survival curve than above-median.</p>
{fig("11_km_early_indicators.png", "Figure 8 — Kaplan–Meier by ECOG worsening over Days 0–99, ≥5% weight loss, and latest QLQ-C30 global health (median split).")}

<h2>8 · Univariate signal ranking</h2>
<p>We computed direction-agnostic univariate Harrell's C for all {S['n_features_tested_univariate']} features with ≥50
non-missing values and ≥2 distinct levels, using the exact competition concordance (verified against
<code>lifelines.utils.concordance_index</code> to machine precision). The distribution is <b>weak</b>: median C =
{S['uni_median']}, only {S['uni_n_above_0.55']} features exceed 0.55 and a single feature (prior systemic therapy start
day) exceeds 0.60. This is typical of real-world clinical survival data and argues for regularised models that pool
many weak signals rather than a handful of strong predictors.</p>
<div class="scroll">{df_to_html(top20)}</div>
{fig("04_univariate_cindex.png", "Figure 9 — Top 30 features by univariate Harrell C-index (direction-agnostic; 0.5 = no signal), coloured by feature block.")}
<p>Group maxima: prior therapy 0.603, baseline 0.567, vital signs 0.547, QoL 0.547, ECG 0.545, ECOG 0.540,
safety/history counts 0.533. The strongest continuous features from the longitudinal tables are mean systolic blood
pressure (lower = worse, C = 0.547), the standard deviation of the QLQ-C30 functional score (0.547), ECG RR interval
(0.545) and QLQ-BR23 peripheral/functional score (0.543).</p>
<p>Leakage check: the largest absolute Spearman correlation of any top-22 feature with <code>log(PROGRESSDAY)</code> is
0.20 (prior-therapy timing, explained by biology and censoring), and no feature is dated after Day 99. There is no
mechanical leakage of follow-up length into the features.</p>
{fig("09_top_feature_correlation.png", "Figure 10 — Spearman correlation among the top-22 univariate features and log(follow-up duration).")}

<h2>9 · Implications for the modelling plan</h2>
<ol>
<li><b>Metric and CV.</b> The competition metric is the 50/50 average of Harrell's C inside STUDYTYPE 1 and 2. Train
contains only STUDYTYPE = 2, so CV can only measure the STUDYTYPE = 2 half; use OOF concordance within STUDYTYPE = 2,
with stratified folds on (event, follow-up-time quartile). Expect hidden STUDYTYPE = 1 to score differently — robustness
matters more than an extra 0.005 CV.</li>
<li><b>Drop train-constant columns.</b> {S['n_constant']} columns are constant in train (60 all-zero); they carry no
learnable weight and will be active in the hidden test set. Exclude them from the feature matrix so no model can rely
on them.</li>
<li><b>Encode structural missingness explicitly.</b> Prior-therapy presence (54% of patients) and prior-therapy recency
are the strongest signal and must be encoded as a count/timing plus a presence indicator, with "no prior therapy" as
its own state (not median-imputed). Same for SAE/CTC blocks (fill 0 when parent count is 0, flag "uncoded events").</li>
<li><b>Regularisation over feature selection.</b> With 291 baseline features and weak univariate signal on 1,146
patients, a penalised Cox / gradient-boosted survival model using many weak features should beat a small hand-picked
set. Start with Coxnet (elastic net) and XGBoost/LightGBM/CatBoost survival objectives, then compare.</li>
<li><b>Clinical features worth explicit engineering.</b> METALOC4 (and the 6 site flags), METALOC3/5, receptor status
block + "all receptor statuses missing" flag, age group and continuous <code>STAGEINITDAY</code>, prior-therapy timing
(first start, last end, number of lines, drug class counts), ECOG trajectory (first/max/worsening), weight trajectory
(% change, ≥5% loss), QoL baseline/last/change, QTcF max and threshold flags, and the SAE/CTC/MH/CM count blocks.</li>
<li><b>Handle outliers and sentinels.</b> Clip/winsorise ECG intervals, treat sentinel codes (97/98/99 = unknown/other,
<code>STAGEINIT 8</code> = Stage IV, missing <code>HISTGRAD 99</code>) explicitly; they are not numeric magnitudes.</li>
<li><b>Honest expectation.</b> No single feature reaches even 0.60 C-index; the top features are missing for half the
cohort. A realistic target for a well-regularised model is clearly above 0.55 and likely in the low 0.6s out-of-fold
on the observational stratum. The write-up and reproducible pipeline are as valuable as the leaderboard position.</li>
</ol>

<h2>10 · Survival modelling (round 1)</h2>
<p>Feature matrix: the 558 engineered features minus 71 columns that are constant in train, plus one-hot
encodings of the six baseline categoricals (<code>ETHNIC</code>, <code>AGEGROUP</code>, <code>STAGEINIT</code>,
<code>STAGEBSL</code>, <code>HISTGRAD</code>, <code>MENOSTAT</code>) with an explicit missing level →
<b>519 design columns</b>. Evaluation: 5-fold CV stratified on (event × follow-up-time quartile), fixed seed,
pooled out-of-fold Harrell's C-index (the metric on the only stratum present in train, STUDYTYPE = 2).
All imputation/scaling is fit inside each fold.</p>
<h3>Models compared</h3>
<ul>
<li><b>single_prior</b> — the strongest EDA feature on its own (prior-therapy start day; no prior = lowest risk).</li>
<li><b>Coxnet</b> — elastic-net Cox, l1_ratio 0.5, penalty chosen by inner 3-fold CV in every outer fold.</li>
<li><b>RSF</b> — random survival forest (400 trees, min leaf 15, sqrt features).</li>
<li><b>GBSA</b> — gradient-boosted survival analysis (150 components, lr 0.05, depth 2, subsample 0.7).</li>
<li><b>XGB-Cox</b> and <b>XGB-AFT</b> — XGBoost <code>survival:cox</code> and <code>survival:aft</code>
(eta 0.03, depth 3, colsample 0.4, min_child_weight 10, 400 rounds).</li>
<li><b>Blends</b> — rank averages of OOF predictions.</li>
</ul>
<h3>Cross-validation results</h3>
{"" if res is None else '<div class="scroll">' + df_to_html(res_show) + '</div>'}
{"" if res is None else figm("cv_comparison.png", "Figure 11 — 5-fold out-of-fold Harrell C-index for each survival model (bars) with fold SD (error bars).")}
<p><b>Reading.</b> The single strongest hand-built feature already gives 0.5735; every multivariate model beats
it, confirming that the signal is spread across many weak features. GBSA is the best single model (0.6213) and
the 5-model rank blend reaches 0.6221 — a gain that sits inside fold noise (SD ≈ 0.03) but is preferred for
robustness. Fold 4 is consistently the weakest (0.58–0.60), pointing at a harder long-follow-up subpopulation.</p>
<h3>Round 2 — v2 features, tuned hyper-parameters, shift stress</h3>
<p>Fourteen clinically motivated extra features (number of metastatic sites, receptor-status count/missing
flags, ≥5%/≥10% weight-loss flags, QTcF &gt;480/500 ms flags, prior-therapy recency ≤365/730 d, prior-therapy
span, log prior-therapy start, baseline ECOG ≥1, row-level missingness count) and a small grid over
XGBoost hyper-parameters (depth 2–4, eta 0.02–0.05, colsample 0.2–0.6, subsample 0.7–0.9,
min_child_weight 5–20, l2 1–10) were evaluated on the <b>same folds</b>.</p>
<div class="scroll"><table class="tbl">
<tr><th>Variant</th><th>CV C-index</th></tr>
<tr><td>XGB-Cox, v1 features, baseline params</td><td>0.6128</td></tr>
<tr><td>XGB-Cox, v2 features, baseline params</td><td>0.6183</td></tr>
<tr><td>XGB-AFT, v1 features, baseline params</td><td>0.6122</td></tr>
<tr><td>XGB-AFT, v2 features, baseline params</td><td>0.6142</td></tr>
<tr><td>XGB-Cox, v2 + tuned (eta .02, depth 3, colsample .2, subsample .9, mcw 5, l2 1, 800 rounds)</td><td>0.6226</td></tr>
<tr><td>XGB-AFT, v2 + tuned (eta .02, depth 2, colsample .2, subsample .7, mcw 15, l2 10, 800 rounds)</td><td>0.6224</td></tr>
<tr><td><b>Rank blend of the two tuned models</b></td><td><b>0.6249</b></td></tr>
<tr><td>Shift stress: mask all 24 ECG QRS/PR-derived features to NaN — blend</td><td>0.6271</td></tr>
</table></div>
<p><b>Round-2 reading.</b> Extra features add ≈0.005; stronger regularisation adds twice that (best
single-model scores go 0.613/0.612 → 0.6226/0.6224, blend 0.6150 → 0.6249). Masking all ECG QRS/PR features
— the ones always missing in the <code>STUDYTYPE = 1</code> trial stratum — changes nothing (0.6271), confirming
the ranking does not depend on them. Gain-importance on the full-train Cox model is spread very thinly across
hundreds of features (top feature ≈0.8% of total gain; by block: ECG 24.5%, vitals 19.2%, QoL 19.1%,
prior therapy 13.2%, safety/history counts 10.5%, baseline 10.0%, ECOG 3.5%) — the quantitative counterpart of
the weak univariate EDA signal. CatBoost <code>SurvivalAft</code> was also tried and scored 0.50 out-of-fold,
so it was dropped.</p>
<h3>Kaggle submission</h3>
<p>The EDA + round-2 modelling notebook <code>notebooks/novartis_breastcancer_xgb_blend.ipynb</code>
(kernel <code>sanyaoluameye/novartis-notebook-xgb-blend</code>, v2) contains the exploratory analysis, the
feature builder, the 5-fold CV check, the shift-mask check, the tuned XGB-Cox/AFT blend and a feature-importance
audit, and writes <code>submission.csv</code>. The earlier script kernel
(<code>sanyaoluameye/novartis-breast-cancer-eda-survival-blend</code>) uses the round-1 models and scored a
public LB of 0.670 (ref 60080487). The round-2 notebook submission (ref 60102525) scored a
<b>public leaderboard 0.680</b>; the top of the public LB was ≈ 0.71 at the time. The public LB is 35% of the
hidden test, so this is a noisy but encouraging signal — the hidden STUDYTYPE = 1 stratum and its feature
availability evidently score better than the training-stratum CV.</p>
<h3>Next steps</h3>
<ol>
<li>Bring the 5-model blend (Coxnet + RSF + GBSA) onto Kaggle (wheel dataset for scikit-survival, or
re-implement with available libraries) — local CV 0.6221 before round-2 tuning.</li>
<li>Re-tune GBSA/Coxnet with the v2 features and stronger regularisation; repeated-CV (multiple seeds) for
stable model selection.</li>
<li>Feature work on the dominant axis: prior-therapy timing/count × METALOC4/receptor status interactions;
CMATC top-class summaries; SAE/CTC counts.</li>
<li>Audit feature importances for STUDYTYPE = 1 robustness (done: train-constant columns dropped, QRS/PR
masking neutral).</li>
<li>Public notebook write-up of the EDA + CV design as the reproducibility artefact (done in the notebook).</li>
</ol>

<h2>11 · Deliverables generated by this analysis</h2>
<ul>
<li><code>src/eda.py</code> — reproducible EDA script (all figures and tables).</li>
<li><code>src/build_features.py</code> — patient-level feature builder (558 engineered features) for train and test
with identical logic.</li>
<li><code>src/metrics.py</code> — exact competition metric, verified against lifelines.</li>
<li><code>src/cv.py</code>, <code>src/run_models.py</code> — CV design and the 5-model benchmark.</li>
<li><code>src/predict.py</code> — full-train 5-model blend → <code>submission.csv</code>.</li>
<li><code>src/make_kernel.py</code>, <code>kaggle_kernel/</code> — the submitted Kaggle kernel (XGB-Cox + XGB-AFT).</li>
<li><code>reports/eda/figures/</code> — 11 PNG figures; <code>reports/eda/tables/</code> — 8 CSV tables;
<code>reports/eda/summary.json</code> — headline numbers.</li>
<li><code>reports/models/</code> — CV results, OOF predictions, comparison chart, model report.</li>
<li><code>reports/NOVARTIS_REPORT.html</code> / <code>.pdf</code> — this merged report.</li>
</ul>
<div class="footer">Generated from the competition download of 15 Dec 2026 · metric = Domain-Stratified Harrell's
Concordance Index (equal-weight STUDYTYPE 1 and 2) · code and artefacts committed to the project repository.</div>
</main></body></html>"""

    OUTDIR = ROOT / "reports"
    (OUTDIR / "NOVARTIS_REPORT.html").write_text(html)

    # ----------------------------------------------------------------- Markdown
    md = f"""# EDA & Modelling — Novartis Breast Cancer Progression Prediction

Day-99 landmark · 1,146 labelled patients · metric: Domain-Stratified Harrell's Concordance Index.

## Headline numbers

- 1,146 patients, 295 columns in `train.csv` (291 features + ID + targets + STUDYTYPE); 1.16 MB total.
- {S['n_events']} progression events (52.9%); {S['n_censored']} censored (47.1%); target time 100–2,515 days, median 772.5.
- Kaplan–Meier median PFS {S['km_median_pfs']:.0f} days; 1-year PFS {kp:.1f}%; 2-year PFS {S['km_surv_730d']*100:.1f}%.
- 558 engineered patient-level features from 8 tables (builder in `src/build_features.py`).
- {S['n_all_zero']} train columns all-zero (incl. THERAPY5 + 59 alias columns); 4 of them non-zero in the 6-row test placeholder.
- Missingness is structural (SAE 86.3%, CTC 67.6%, MH 19.9%, CM 0%, AEACNRIB 54.2%).
- Univariate Harrell C: median {S['uni_median']}, only {S['uni_n_above_0.55']} features > 0.55, one > 0.60
  (prior systemic therapy start day, 0.603).

## Files

| file | rows | cols | patients |
|---|---|---|---|
""" + "\n".join(
        f"| {r['file']} | {r['rows']} | {r['cols']} | {r['patients']} |" for _, r in fo.iterrows()
    ) + f"""

## Univariate top 20

{md_table(top20)}

## Log-rank tests

{md_table(lr_show)}

## Longitudinal coverage

{md_table(cov_show)}

## Figures

See `reports/eda/figures/` — 01 outcome overview, 02 KM subgroups, 03 missingness, 04 top univariate C,
05 longitudinal coverage, 06 data quality trajectories, 07 prior therapy, 08 categorical event rates,
09 top-feature correlation, 10 early trajectories by outcome, 11 KM early indicators;
`reports/models/cv_comparison.png` — CV model comparison (Figure 11 in the HTML report).

## Modelling (round 1)

519 design columns (558 engineered − 71 train-constant + one-hot categoricals). 5-fold CV stratified on
event × follow-up quartile, pooled OOF Harrell's C.

{res_md}

- 5-model rank blend (Coxnet + RSF + GBSA + XGB-Cox + XGB-AFT): **0.6221**; GBSA alone 0.6213.
- Round 2 (v2 features + tuned XGB): Cox 0.6226, AFT 0.6224, blend **0.6249**; shift-masked blend 0.6271.
- Kaggle submission kernel (offline image lacks scikit-survival): XGB-Cox + XGB-AFT rank blend, local CV 0.6150.
  Kernel `sanyaoluameye/novartis-breast-cancer-eda-survival-blend`, submission ref 60080487 → **public LB 0.670**
  (top of public LB ≈ 0.71 at the time).

Full HTML report: `reports/NOVARTIS_REPORT.html` (PDF: `reports/NOVARTIS_REPORT.pdf`).
"""
    OUTDIR = ROOT / "reports"
    (OUTDIR / "NOVARTIS_REPORT.md").write_text(md)
    print("wrote", OUTDIR / "NOVARTIS_REPORT.html", "and", OUTDIR / "NOVARTIS_REPORT.md")


if __name__ == "__main__":
    main()
