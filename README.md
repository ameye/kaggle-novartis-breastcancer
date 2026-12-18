# Novartis — Breast Cancer Progression Prediction

Kaggle Featured Code Competition (Dec 2026 – Mar 2027).
Predict relative progression risk from a patient's history plus the first 99 days of
treatment (Day-99 landmark, `PROGRESSDAY > 99`), spanning an observational registry
(STUDYTYPE = 2) and an interventional trial (STUDYTYPE = 1).

Metric: **Domain-Stratified Harrell's Concordance Index** — Harrell's C computed within
each STUDYTYPE stratum and averaged 50/50. Higher `prediction` = higher progression risk.

## Data (downloaded, gitignored — competition licence)

- `data/train.csv` — 1,146 patients × 295 cols (291 features + ID + targets + STUDYTYPE)
- `data/test.csv` — 6-patient placeholder (3 per STUDYTYPE); replaced at rerun by ~920 patients
- `data/{train,test}/{VS,ECOG,ECG,QS1,QS2,PriorMED,PriorRAD,PriorSUR}.csv` — longitudinal /
  prior-therapy tables, records through Day 99 only
- `data/sample_submission.csv`

## Layout

- `src/metrics.py` — exact competition metric (verified to machine precision vs
  `lifelines.utils.concordance_index`)
- `src/build_features.py` — patient-level feature builder (558 features) for train and test,
  identical code path so column order cannot drift
- `src/eda.py` — full EDA (11 figures, 8 tables, `reports/eda/summary.json`)
- `src/report.py` — builds the self-contained HTML + Markdown EDA report
- `scripts/download_data.sh` — fetch + unpack competition data (kaggle CLI OAuth)
- `reports/eda/EDA_REPORT.html` — **read this first** (open in any browser)
- `reports/eda/EDA_REPORT.md` — Markdown summary
- `reports/eda/figures/`, `reports/eda/tables/` — EDA outputs

## Headline EDA findings

- 606/1,146 patients progress (52.9%); KM median PFS 1,108 days; follow-up 100–2,515 days.
- Train is STUDYTYPE = 2 only; hidden test is ~574 (STUDYTYPE 2) + ~346 (STUDYTYPE 1).
- 60 train columns are all-zero (incl. THERAPY5 + 59 alias columns); 4 turn non-zero in the
  placeholder — drop train-constant columns from the feature matrix.
- Missingness is structural: SAE 86.3%, CTC 67.6%, MH 19.9%, AEACNRIB 54.2% (blank = no event).
- Univariate signal is weak: median Harrell C 0.509; best feature 0.603 (timing of prior
  systemic therapy), then METALOC4 0.567, AGEGROUP 0.554.
- Early-window ECOG worsening (8.5% of patients) is high-yield: 68% progress vs 51%.

## Environment

python3.13 venv at `/opt/data/venv-kaggle` (see `requirements.txt`). Run with
`env -u PYTHONPATH /opt/data/venv-kaggle/bin/python ...` — the shell's `PYTHONPATH` points at a
different interpreter's site-packages.

```bash
env -u PYTHONPATH /opt/data/venv-kaggle/bin/python src/eda.py
env -u PYTHONPATH /opt/data/venv-kaggle/bin/python src/report.py
```
