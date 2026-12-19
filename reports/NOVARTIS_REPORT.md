# EDA & Modelling — Novartis Breast Cancer Progression Prediction

Day-99 landmark · 1,146 labelled patients · metric: Domain-Stratified Harrell's Concordance Index.

## Headline numbers

- 1,146 patients, 295 columns in `train.csv` (291 features + ID + targets + STUDYTYPE); 1.16 MB total.
- 606 progression events (52.9%); 540 censored (47.1%); target time 100–2,515 days, median 772.5.
- Kaplan–Meier median PFS 1108 days; 1-year PFS 82.0%; 2-year PFS 63.3%.
- 558 engineered patient-level features from 8 tables (builder in `src/build_features.py`).
- 60 train columns all-zero (incl. THERAPY5 + 59 alias columns); 4 of them non-zero in the 6-row test placeholder.
- Missingness is structural (SAE 86.3%, CTC 67.6%, MH 19.9%, CM 0%, AEACNRIB 54.2%).
- Univariate Harrell C: median 0.5088, only 10 features > 0.55, one > 0.60
  (prior systemic therapy start day, 0.603).

## Files

| file | rows | cols | patients |
|---|---|---|---|
| train.csv | 1146 | 295 | 1146 |
| test.csv | 6 | 293 | 6 |
| train/VS.csv | 4632 | 7 | 1120 |
| train/ECOG.csv | 4311 | 3 | 1041 |
| train/ECG.csv | 2324 | 9 | 930 |
| train/QS1.csv | 1336 | 5 | 889 |
| train/QS2.csv | 1335 | 4 | 887 |
| train/PriorMED.csv | 1180 | 7 | 622 |
| train/PriorRAD.csv | 738 | 5 | 600 |
| train/PriorSUR.csv | 909 | 3 | 725 |
| test/VS.csv | 8 | 7 | 6 |
| test/ECOG.csv | 7 | 3 | 5 |
| test/ECG.csv | 6 | 9 | 5 |
| test/QS1.csv | 6 | 5 | 4 |
| test/QS2.csv | 6 | 4 | 4 |
| test/PriorMED.csv | 4 | 7 | 4 |
| test/PriorRAD.csv | 3 | 5 | 3 |
| test/PriorSUR.csv | 4 | 3 | 4 |

## Univariate top 20

| Feature            | Group         |   Harrell C | Direction   |   n (non-missing) |   Missing % |
|:-------------------|:--------------|------------:|:------------|------------------:|------------:|
| PM_first_start_day | Prior therapy |      0.6026 | higher=risk |               608 |        46.9 |
| PM_since_last_end  | Prior therapy |      0.59   | lower=risk  |               597 |        47.9 |
| PM_last_end_day    | Prior therapy |      0.59   | higher=risk |               597 |        47.9 |
| PR_since_last_end  | Prior therapy |      0.5894 | lower=risk  |               561 |        51   |
| PR_last_end_day    | Prior therapy |      0.5894 | higher=risk |               561 |        51   |
| METALOC4           | Baseline      |      0.5666 | higher=risk |              1146 |         0   |
| PR_set_3_n         | Prior therapy |      0.5662 | higher=risk |                94 |        91.8 |
| AGEGROUP           | Baseline      |      0.5536 | lower=risk  |              1146 |         0   |
| PS_last_day        | Prior therapy |      0.553  | higher=risk |               719 |        37.3 |
| PS_since_last      | Prior therapy |      0.553  | lower=risk  |               719 |        37.3 |
| VS_SYSBP_mean      | VS            |      0.5468 | lower=risk  |               971 |        15.3 |
| QS1_SCORE2_std     | QoL           |      0.5468 | higher=risk |               442 |        61.4 |
| ECG_RRINTERV_mean  | ECG           |      0.5447 | lower=risk  |               692 |        39.6 |
| VS_SYSBP_min       | VS            |      0.5445 | lower=risk  |               971 |        15.3 |
| ECG_RRINTERV_max   | ECG           |      0.5436 | lower=risk  |               692 |        39.6 |
| QS2_SCORE5_first   | QoL           |      0.5429 | lower=risk  |               884 |        22.9 |
| QS2_SCORE5_base    | QoL           |      0.5429 | lower=risk  |               884 |        22.9 |
| ECG_RRINTERV_min   | ECG           |      0.5418 | lower=risk  |               692 |        39.6 |
| QS2_SCORE5_max     | QoL           |      0.541  | lower=risk  |               884 |        22.9 |
| VS_SYSBP_max       | VS            |      0.5408 | lower=risk  |               971 |        15.3 |

## Log-rank tests

| Variable   |   Levels |   Log-rank p |
|:-----------|---------:|-------------:|
| METALOC4   |        2 |      0       |
| ETHNIC     |        5 |      0       |
| META       |        2 |      0.0006  |
| AGEGROUP   |        5 |      0.00084 |
| HISTGRAD   |        5 |      0.002   |
| RECSTATUS3 |        2 |      0.006   |
| RECSTATUS2 |        2 |      0.011   |
| THERAPY2   |        2 |      0.016   |
| METALOC3   |        2 |      0.017   |
| THERAPY1   |        2 |      0.022   |
| STAGEBSL   |        7 |      0.065   |
| METALOC2   |        2 |      0.133   |
| THERAPY4   |        2 |      0.16    |
| METALOC6   |        2 |      0.226   |
| LOC        |        2 |      0.281   |
| AEACNRIB   |        2 |      0.433   |
| RECSTATUS1 |        2 |      0.489   |
| THERAPY3   |        2 |      0.567   |
| METALOC1   |        2 |      0.727   |
| METALOC5   |        2 |      0.767   |
| MENOSTAT   |        2 |      0.869   |

## Longitudinal coverage

| Table    |   Patients |   Rows |   % patients |   Rows / patient |
|:---------|-----------:|-------:|-------------:|-----------------:|
| VS       |       1120 |   4632 |         97.7 |             4.14 |
| ECOG     |       1041 |   4311 |         90.8 |             4.14 |
| ECG      |        930 |   2324 |         81.2 |             2.5  |
| QS1      |        889 |   1336 |         77.6 |             1.5  |
| QS2      |        887 |   1335 |         77.4 |             1.51 |
| PriorMED |        622 |   1180 |         54.3 |             1.9  |
| PriorRAD |        600 |    738 |         52.4 |             1.23 |
| PriorSUR |        725 |    909 |         63.3 |             1.25 |

## Figures

See `reports/eda/figures/` — 01 outcome overview, 02 KM subgroups, 03 missingness, 04 top univariate C,
05 longitudinal coverage, 06 data quality trajectories, 07 prior therapy, 08 categorical event rates,
09 top-feature correlation, 10 early trajectories by outcome, 11 KM early indicators;
`reports/models/cv_comparison.png` — CV model comparison (Figure 11 in the HTML report).

## Modelling (round 1)

519 design columns (558 engineered − 71 train-constant + one-hot categoricals). 5-fold CV stratified on
event × follow-up quartile, pooled OOF Harrell's C.

| Model                         |   CV C-index |   Fold mean |   Fold SD | Notes                                    |
|:------------------------------|-------------:|------------:|----------:|:-----------------------------------------|
| blend_coxnet+xgb_cox+rsf+gbsa |       0.6221 |      0.6227 |    0.0278 | rank average                             |
| gbsa                          |       0.6213 |      0.6229 |    0.0312 | 150 comps, lr .05, depth 2               |
| blend_coxnet+xgb_cox+rsf      |       0.6191 |      0.6192 |    0.0276 | rank average                             |
| xgb_cox                       |       0.6128 |      0.6124 |    0.0217 | eta .03, depth 3, 400 rounds             |
| xgb_aft                       |       0.6122 |      0.6133 |    0.0201 | eta .03, depth 3, 400 rounds             |
| rsf                           |       0.6081 |      0.6099 |    0.0305 | 400 trees, leaf 15                       |
| coxnet                        |       0.5994 |      0.6045 |    0.0274 | l1_ratio=0.5, inner-CV alpha             |
| single_prior                  |       0.5735 |      0.5742 |    0.0233 | PM_first_start_day, no-prior=lowest risk |

- 5-model rank blend (Coxnet + RSF + GBSA + XGB-Cox + XGB-AFT): **0.6221**; GBSA alone 0.6213.
- Round 2 (v2 features + tuned XGB): Cox 0.6226, AFT 0.6224, blend **0.6249**; shift-masked blend 0.6271.
- Kaggle submission kernel (offline image lacks scikit-survival): XGB-Cox + XGB-AFT rank blend, local CV 0.6150.
  Kernel `sanyaoluameye/novartis-breast-cancer-eda-survival-blend`, submission ref 60080487 → **public LB 0.670**
  (top of public LB ≈ 0.71 at the time).

Full HTML report: `reports/NOVARTIS_REPORT.html` (PDF: `reports/NOVARTIS_REPORT.pdf`).
