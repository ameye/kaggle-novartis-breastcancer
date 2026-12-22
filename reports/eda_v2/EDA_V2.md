# Novartis — Breast Cancer Progression Prediction · EDA (graphs for every variable)

**Cohort:** 1146 patients (all observational `STUDYTYPE=2`), **606 progression events** (52.9%). Each variable is graphed with its dictionary meaning and univariate Harrell's C (0.5 = no signal; > 0.5 = higher → higher risk).


## Outcome


![KM](figures/km_overall.png){width=100%}
Kaplan–Meier median PFS = **1108 days**; raw median PROGRESSDAY 772 d. PROGRESSDAY spans 100–2515 d.

**PROGRESSDAY** — TARGET time to progression/censoring (shown for reference only).


![hist](figures/hist_progressday.png){width=100%}

## Demographics & disease

**ETHNIC** — Race / ethnicity · non-null 1146, unique 5, C = 0.505 (higher → higher risk) · signal 0.005

![ETHNIC](figures/var_ethnic.png){width=100%}

| Level     |    n |   events | event%   |
|:----------|-----:|---------:|:---------|
| Caucasian | 1104 |      579 | 52.4%    |
| Black     |    1 |        1 | 100.0%   |
| Asian     |    4 |        3 | 75.0%    |
| Unknown   |    7 |        5 | 71.4%    |
| Other     |   30 |       18 | 60.0%    |

(χ² p = 5.03e-01)


**MENOSTAT** — Baseline menopausal status · non-null 1135, unique 2, C = 0.498 (higher → lower risk) · signal 0.002

![MENOSTAT](figures/var_menostat.png){width=100%}

| Level               |    n |   events | event%   |
|:--------------------|-----:|---------:|:---------|
| pre-/perimenopausal |  119 |       68 | 57.1%    |
| postmenopausal      | 1016 |      532 | 52.4%    |

(χ² p = 3.73e-01)


**AGEGROUP** — Baseline age bracket · non-null 1146, unique 5, C = 0.446 (higher → lower risk) · signal 0.054

![AGEGROUP](figures/var_agegroup.png){width=100%}

| Level   |   n |   events | event%   |
|:--------|----:|---------:|:---------|
| <50     | 107 |       60 | 56.1%    |
| 50-<60  | 257 |      159 | 61.9%    |
| 60-<70  | 343 |      189 | 55.1%    |
| 70-<80  | 315 |      151 | 47.9%    |
| >=80    | 124 |       47 | 37.9%    |

(χ² p = 9.17e-05)


**STAGEINIT** — AJCC breast-cancer stage at initial diagnosis · non-null 1092, unique 7, C = 0.482 (higher → lower risk) · signal 0.018

![STAGEINIT](figures/var_stageinit.png){width=100%}

| Level   |   n |   events | event%   |
|:--------|----:|---------:|:---------|
| IA      | 119 |       64 | 53.8%    |
| IIA     | 212 |      116 | 54.7%    |
| IIB     | 157 |       90 | 57.3%    |
| IIIA    | 111 |       66 | 59.5%    |
| IIIB    |  37 |       17 | 45.9%    |
| IIIC    |  63 |       37 | 58.7%    |
| IV      | 393 |      198 | 50.4%    |

(χ² p = 4.61e-01)


**STAGEBSL** — AJCC breast-cancer stage at Baseline · non-null 1136, unique 7, C = 0.510 (higher → higher risk) · signal 0.010

![STAGEBSL](figures/var_stagebsl.png){width=100%}

| Level   |    n |   events | event%   |
|:--------|-----:|---------:|:---------|
| IA      |    1 |        0 | 0.0%     |
| IIA     |    2 |        0 | 0.0%     |
| IIB     |    3 |        0 | 0.0%     |
| IIIA    |    3 |        0 | 0.0%     |
| IIIB    |    9 |        1 | 11.1%    |
| IIIC    |    5 |        1 | 20.0%    |
| IV      | 1113 |      602 | 54.1%    |

(χ² p = 3.84e-03)


**META** — Baseline metastatic disease indicator · non-null 1138, unique 2, C = 0.511 (higher → higher risk) · signal 0.011

![META](figures/var_meta.png){width=100%}

|   Level |    n |   events | event%   |
|--------:|-----:|---------:|:---------|
|       0 |   22 |        2 | 9.1%     |
|       1 | 1116 |      603 | 54.0%    |

(χ² p = 7.26e-05)


**LOC** — Baseline locally-advanced disease indicator · non-null 1142, unique 2, C = 0.486 (higher → lower risk) · signal 0.014

![LOC](figures/var_loc.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 309 |      171 | 55.3%    |
|       1 | 833 |      434 | 52.1%    |

(χ² p = 3.64e-01)


**HISTGRAD** — Histological tumor grade · non-null 1060, unique 5, C = 0.535 (higher → higher risk) · signal 0.035

![HISTGRAD](figures/var_histgrad.png){width=100%}

| Level               |   n |   events | event%   |
|:--------------------|----:|---------:|:---------|
| well differentiated |  75 |       31 | 41.3%    |
| moderately          | 692 |      368 | 53.2%    |
| poorly              | 277 |      162 | 58.5%    |
| undifferentiated    |   5 |        4 | 80.0%    |
| Unknown             |  11 |        2 | 18.2%    |

(χ² p = 6.73e-03)


**RECSTATUS1** — Tumor receptor status 1 (masked) · non-null 1010, unique 2, C = 0.503 (higher → higher risk) · signal 0.003

![RECSTATUS1](figures/var_recstatus1.png){width=100%}

| Level    |   n |   events | event%   |
|:---------|----:|---------:|:---------|
| Negative | 980 |      529 | 54.0%    |
| Positive |  30 |       19 | 63.3%    |

(χ² p = 4.08e-01)


**RECSTATUS2** — Tumor receptor status 2 (masked) · non-null 1053, unique 2, C = 0.482 (higher → lower risk) · signal 0.018

![RECSTATUS2](figures/var_recstatus2.png){width=100%}

| Level    |   n |   events | event%   |
|:---------|----:|---------:|:---------|
| Negative | 135 |       86 | 63.7%    |
| Positive | 918 |      483 | 52.6%    |

(χ² p = 2.03e-02)


**RECSTATUS3** — Tumor receptor status 3 (masked) · non-null 1056, unique 2, C = 0.494 (higher → lower risk) · signal 0.006

![RECSTATUS3](figures/var_recstatus3.png){width=100%}

| Level    |    n |   events | event%   |
|:---------|-----:|---------:|:---------|
| Negative |   16 |       11 | 68.8%    |
| Positive | 1040 |      561 | 53.9%    |

(χ² p = 3.54e-01)


**STAGEINITDAY** — Day of initial-diagnosis staging (<= 99) · non-null 1146, unique 784, C = 0.519 (higher → higher risk) · signal 0.019

![STAGEINITDAY](figures/var_stageinitday.png){width=100%}

|    n |   missing |    min |   median |   max |     mean |     std |
|-----:|----------:|-------:|---------:|------:|---------:|--------:|
| 1146 |         0 | -16570 |    -1208 |  -0.5 | -2245.37 | 2769.58 |

**METALOC1** — Metastatic involvement, masked anatomical site 1 · non-null 1146, unique 2, C = 0.493 (higher → lower risk) · signal 0.007

![METALOC1](figures/var_metaloc1.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 865 |      453 | 52.4%    |
|       1 | 281 |      153 | 54.4%    |

(χ² p = 5.91e-01)


**METALOC2** — Metastatic involvement, masked anatomical site 2 · non-null 1146, unique 2, C = 0.511 (higher → higher risk) · signal 0.011

![METALOC2](figures/var_metaloc2.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 399 |      201 | 50.4%    |
|       1 | 747 |      405 | 54.2%    |

(χ² p = 2.38e-01)


**METALOC3** — Metastatic involvement, masked anatomical site 3 · non-null 1146, unique 2, C = 0.504 (higher → higher risk) · signal 0.004

![METALOC3](figures/var_metaloc3.png){width=100%}

|   Level |    n |   events | event%   |
|--------:|-----:|---------:|:---------|
|       0 | 1134 |      596 | 52.6%    |
|       1 |   12 |       10 | 83.3%    |

(χ² p = 6.67e-02)


**METALOC4** — Metastatic involvement, masked anatomical site 4 · non-null 1146, unique 2, C = 0.567 (higher → higher risk) · signal 0.067

![METALOC4](figures/var_metaloc4.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 924 |      453 | 49.0%    |
|       1 | 222 |      153 | 68.9%    |

(χ² p = 1.47e-07)


**METALOC5** — Metastatic involvement, masked anatomical site 5 · non-null 1146, unique 2, C = 0.491 (higher → lower risk) · signal 0.009

![METALOC5](figures/var_metaloc5.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 841 |      446 | 53.0%    |
|       1 | 305 |      160 | 52.5%    |

(χ² p = 9.17e-01)


**METALOC6** — Metastatic involvement, masked anatomical site 6 · non-null 1146, unique 2, C = 0.488 (higher → lower risk) · signal 0.012

![METALOC6](figures/var_metaloc6.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 898 |      482 | 53.7%    |
|       1 | 248 |      124 | 50.0%    |

(χ² p = 3.40e-01)



## Baseline therapy (THERAPY1–5)

**THERAPY1** — Baseline therapy: SERD (Fulvestrant) · non-null 1146, unique 2, C = 0.522 (higher → higher risk) · signal 0.022

![THERAPY1](figures/var_therapy1.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 908 |      468 | 51.5%    |
|       1 | 238 |      138 | 58.0%    |

(χ² p = 8.93e-02)


**THERAPY2** — Baseline therapy: non-steroidal aromatase inhibitor (Anastrozole/Letrozole) · non-null 1146, unique 2, C = 0.474 (higher → lower risk) · signal 0.026

![THERAPY2](figures/var_therapy2.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 276 |      158 | 57.2%    |
|       1 | 870 |      448 | 51.5%    |

(χ² p = 1.10e-01)


**THERAPY3** — Baseline therapy: steroidal aromatase inhibitor (Exemestane) · non-null 1146, unique 2, C = 0.503 (higher → higher risk) · signal 0.003

![THERAPY3](figures/var_therapy3.png){width=100%}

|   Level |    n |   events | event%   |
|--------:|-----:|---------:|:---------|
|       0 | 1085 |      576 | 53.1%    |
|       1 |   61 |       30 | 49.2%    |

(χ² p = 6.43e-01)


**THERAPY4** — Baseline therapy: chemotherapy · non-null 1146, unique 2, C = 0.498 (higher → lower risk) · signal 0.002

![THERAPY4](figures/var_therapy4.png){width=100%}

|   Level |    n |   events | event%   |
|--------:|-----:|---------:|:---------|
|       0 | 1131 |      601 | 53.1%    |
|       1 |   15 |        5 | 33.3%    |

(χ² p = 2.05e-01)


**THERAPY5** — GnRH analogue (Goserelin) · all-zero in train (active only for STUDYTYPE=1 in the hidden test); no figure.


## Adverse events, medical history & concomitant medication

**SAECOUNT** — Serious Adverse Event count (observation window) · non-null 1146, unique 9, C = 0.515 (higher → higher risk) · signal 0.015

![SAECOUNT](figures/var_saecount.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 974 |      521 | 53.5%    |
|       1 | 117 |       58 | 49.6%    |
|       2 |  28 |       14 | 50.0%    |
|       3 |  15 |        9 | 60.0%    |
|       4 |   6 |        1 | 16.7%    |
|       5 |   2 |        1 | 50.0%    |
|       6 |   2 |        1 | 50.0%    |
|       7 |   1 |        0 | 0.0%     |
|       8 |   1 |        1 | 100.0%   |

(χ² p = 6.20e-01)


**CTCCOUNT** — CTCAE grade >=3 adverse-event count (observation window) · non-null 1146, unique 9, C = 0.508 (higher → higher risk) · signal 0.008

![CTCCOUNT](figures/var_ctccount.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       0 | 775 |      409 | 52.8%    |
|       1 | 250 |      126 | 50.4%    |
|       2 |  74 |       46 | 62.2%    |
|       3 |  27 |       15 | 55.6%    |
|       4 |  11 |        5 | 45.5%    |
|       5 |   3 |        1 | 33.3%    |
|       6 |   2 |        2 | 100.0%   |
|       7 |   2 |        1 | 50.0%    |
|       8 |   2 |        1 | 50.0%    |

(χ² p = 6.75e-01)


**MHCOUNT** — Medical-history count (baseline) · non-null 1146, unique 17, C = 0.493 (higher → lower risk) · signal 0.007

![MHCOUNT](figures/var_mhcount.png){width=100%}

|    n |   missing |   min |   median |   max |   mean |   std |
|-----:|----------:|------:|---------:|------:|-------:|------:|
| 1146 |         0 |     0 |        2 |    20 |  2.492 | 2.497 |

**CMCOUNT** — Concomitant-medication count (observation window) · non-null 1146, unique 28, C = 0.522 (higher → higher risk) · signal 0.022

![CMCOUNT](figures/var_cmcount.png){width=100%}

|    n |   missing |   min |   median |   max |   mean |   std |
|-----:|----------:|------:|---------:|------:|-------:|------:|
| 1146 |         0 |     0 |        4 |    45 |  4.707 | 4.313 |

**AEACNRIB** — Ribociclib adverse-event dose action (masked) · non-null 525, unique 2, C = 0.509 (higher → higher risk) · signal 0.009

![AEACNRIB](figures/var_aeacnrib.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       1 | 425 |      237 | 55.8%    |
|       2 | 100 |       53 | 53.0%    |

(χ² p = 6.98e-01)



![SAE system organ classes](figures/block_sae.png){width=100%}

![CTCAE grade≥3 SOC](figures/block_ctc.png){width=100%}

![medical-history SOC](figures/block_mh.png){width=100%}

![concomitant-med ATC](figures/block_cm.png){width=100%}

## Longitudinal tables (per-patient baseline value)


### `VS` — 1120 patients, 4632 records (4.1/patient)

**VS.VSTESTDAY** — Assessment day (<= 99) · non-null 1120, unique 49, C = 0.497 (higher → lower risk) · signal 0.003

![VS.VSTESTDAY](figures/var_vs_vstestday.png){width=100%}

|    n |   missing |   min |   median |   max |   mean |   std |
|-----:|----------:|------:|---------:|------:|-------:|------:|
| 1120 |        26 |   -75 |        0 |    62 | -0.555 | 6.951 |

**VS.HRTRATE** — Sitting heart rate (bpm) · non-null 985, unique 72, C = 0.513 (higher → higher risk) · signal 0.013

![VS.HRTRATE](figures/var_vs_hrtrate.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 985 |       161 |    42 |       76 |   126 | 77.984 | 12.301 |

**VS.DIABP** — Diastolic blood pressure (mmHg) · non-null 971, unique 65, C = 0.508 (higher → higher risk) · signal 0.008

![VS.DIABP](figures/var_vs_diabp.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 971 |       175 |    49 |       80 |   126 | 81.077 | 11.148 |

**VS.SYSBP** — Systolic blood pressure (mmHg) · non-null 971, unique 101, C = 0.470 (higher → lower risk) · signal 0.030

![VS.SYSBP](figures/var_vs_sysbp.png){width=100%}

|   n |   missing |   min |   median |   max |    mean |    std |
|----:|----------:|------:|---------:|------:|--------:|-------:|
| 971 |       175 |    80 |      132 |   227 | 135.487 | 19.152 |

**VS.WEIGHT** — Body weight (kg) · non-null 1114, unique 224, C = 0.489 (higher → lower risk) · signal 0.011

![VS.WEIGHT](figures/var_vs_weight.png){width=100%}

|    n |   missing |   min |   median |   max |   mean |    std |
|-----:|----------:|------:|---------:|------:|-------:|-------:|
| 1114 |        32 |    42 |       72 |   150 | 73.838 | 16.045 |

**VS.HEIGHT** — Body height (cm) · non-null 1074, unique 43, C = 0.510 (higher → higher risk) · signal 0.010

![VS.HEIGHT](figures/var_vs_height.png){width=100%}

|    n |   missing |   min |   median |   max |    mean |   std |
|-----:|----------:|------:|---------:|------:|--------:|------:|
| 1074 |        72 |   142 |      165 |   198 | 164.561 | 6.776 |


### `ECOG` — 1041 patients, 4311 records (4.1/patient)

**ECOG.ECOGDAY** — Assessment day (<= 99) · non-null 1041, unique 26, C = 0.505 (higher → higher risk) · signal 0.005

![ECOG.ECOGDAY](figures/var_ecog_ecogday.png){width=100%}

|    n |   missing |   min |   median |   max |   mean |   std |
|-----:|----------:|------:|---------:|------:|-------:|------:|
| 1041 |       105 |     0 |        0 |    97 |  1.317 | 7.708 |

**ECOG.ECOG** — Performance status · non-null 1041, unique 5, C = 0.516 (higher → higher risk) · signal 0.016

![ECOG.ECOG](figures/var_ecog_ecog.png){width=100%}

| Level                |   n |   events | event%   |
|:---------------------|----:|---------:|:---------|
| fully active         | 549 |      284 | 51.7%    |
| restricted strenuous | 409 |      224 | 54.8%    |
| ambulatory, no work  |  70 |       33 | 47.1%    |
| limited self-care    |  12 |        6 | 50.0%    |
| completely disabled  |   1 |        1 | 100.0%   |

(χ² p = 6.08e-01)



### `ECG` — 930 patients, 2324 records (2.5/patient)

**ECG.ECGDAY** — Recording day (<= 99) · non-null 930, unique 100, C = 0.492 (higher → lower risk) · signal 0.008

![ECG.ECGDAY](figures/var_ecg_ecgday.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 930 |       216 |  -236 |        0 |    89 |  0.104 | 17.717 |

**ECG.QTCFTIME** — Fridericia heart-rate-corrected QT interval, QTcF (ms) · non-null 689, unique 478, C = 0.496 (higher → lower risk) · signal 0.004

![ECG.QTCFTIME](figures/var_ecg_qtcftime.png){width=100%}

|   n |   missing |   min |   median |   max |    mean |    std |
|----:|----------:|------:|---------:|------:|--------:|-------:|
| 689 |       457 | 330.2 |    415.9 | 912.4 | 420.276 | 39.705 |

**ECG.QTINTERV** — Uncorrected QT interval (ms) · non-null 883, unique 154, C = 0.476 (higher → lower risk) · signal 0.024

![ECG.QTINTERV](figures/var_ecg_qtinterv.png){width=100%}

|   n |   missing |   min |   median |   max |    mean |    std |
|----:|----------:|------:|---------:|------:|--------:|-------:|
| 883 |       263 |   266 |      386 |   534 | 387.581 | 34.903 |

**ECG.QTINTERCAT** — QT interval category · non-null 883, unique 3, C = 0.500 (higher → higher risk) · signal 0.000

![ECG.QTINTERCAT](figures/var_ecg_qtintercat.png){width=100%}

| Level      |   n |   events | event%   |
|:-----------|----:|---------:|:---------|
| <480 ms    | 873 |      464 | 53.2%    |
| 480-500 ms |   9 |        5 | 55.6%    |
| >500 ms    |   1 |        1 | 100.0%   |

(χ² p = 6.37e-01)


**ECG.QRSINTERV** — QRS duration (ms) [always missing for STUDYTYPE=1] · non-null 873, unique 92, C = 0.492 (higher → lower risk) · signal 0.008

![ECG.QRSINTERV](figures/var_ecg_qrsinterv.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 873 |       273 |     9 |       88 |   198 | 89.845 | 16.963 |

**ECG.PRINTERV** — PR/PQ interval (ms) [always missing for STUDYTYPE=1] · non-null 815, unique 120, C = 0.467 (higher → lower risk) · signal 0.033

![ECG.PRINTERV](figures/var_ecg_printerv.png){width=100%}

|   n |   missing |   min |   median |   max |    mean |    std |
|----:|----------:|------:|---------:|------:|--------:|-------:|
| 815 |       331 |    80 |      154 |   442 | 156.742 | 29.787 |

**ECG.RRINTERV** — RR interval between consecutive beats (ms) · non-null 692, unique 350, C = 0.461 (higher → lower risk) · signal 0.039

![ECG.RRINTERV](figures/var_ecg_rrinterv.png){width=100%}

|   n |   missing |   min |   median |   max |    mean |     std |
|----:|----------:|------:|---------:|------:|--------:|--------:|
| 692 |       454 |   105 |      800 |  1680 | 795.132 | 150.423 |

**ECG.EGHEARTRAT** — ECG-derived ventricular heart rate (bpm) · non-null 914, unique 72, C = 0.526 (higher → higher risk) · signal 0.026

![ECG.EGHEARTRAT](figures/var_ecg_egheartrat.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 914 |       232 |    47 |       76 |   146 | 77.385 | 13.563 |


### `QS1` — 889 patients, 1336 records (1.5/patient)

**QS1.QSDAY** — Questionnaire completion day (<= 99) · non-null 889, unique 75, C = 0.473 (higher → lower risk) · signal 0.027

![QS1.QSDAY](figures/var_qs1_qsday.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 889 |       257 |   -21 |        0 |    99 | 19.162 | 34.914 |

**QS1.SCORE1** — EORTC QLQ-C30 global health / QoL (higher = better) · non-null 877, unique 13, C = 0.463 (higher → lower risk) · signal 0.037

![QS1.SCORE1](figures/var_qs1_score1.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 877 |       269 |     0 |       50 |   100 | 54.958 | 22.532 |

**QS1.SCORE2** — EORTC QLQ-C30 functional summary (higher = better) · non-null 889, unique 96, C = 0.460 (higher → lower risk) · signal 0.040

![QS1.SCORE2](figures/var_qs1_score2.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 889 |       257 |     0 |       67 |   100 | 64.406 | 23.803 |

**QS1.SCORE3** — EORTC QLQ-C30 symptom burden (higher = more symptoms) · non-null 888, unique 80, C = 0.530 (higher → higher risk) · signal 0.030

![QS1.SCORE3](figures/var_qs1_score3.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 888 |       258 |     0 |       25 |    94 | 27.573 | 18.223 |


### `QS2` — 887 patients, 1335 records (1.5/patient)

**QS2.QSDAY** — Questionnaire completion day (<= 99) · non-null 887, unique 77, C = 0.472 (higher → lower risk) · signal 0.028

![QS2.QSDAY](figures/var_qs2_qsday.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 887 |       259 |   -35 |        0 |    99 |  18.78 | 34.842 |

**QS2.SCORE4** — EORTC QLQ-BR23 breast-cancer symptom summary (higher = more symptoms) · non-null 887, unique 81, C = 0.529 (higher → higher risk) · signal 0.029

![QS2.SCORE4](figures/var_qs2_score4.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 887 |       259 |     0 |       19 |    85 | 22.946 | 17.359 |

**QS2.SCORE5** — EORTC QLQ-BR23 disease-specific functional summary (higher = better) · non-null 884, unique 67, C = 0.457 (higher → lower risk) · signal 0.043

![QS2.SCORE5](figures/var_qs2_score5.png){width=100%}

|   n |   missing |   min |   median |   max |   mean |    std |
|----:|----------:|------:|---------:|------:|-------:|-------:|
| 884 |       262 |     0 |       63 |   100 | 61.516 | 19.158 |


### `PriorMED` — 622 patients, 1180 records (1.9/patient)

**PriorMED.PTMEDNAM** — Prior systemic drug class (masked 1-6) · non-null 622, unique 5, C = 0.488 (higher → lower risk) · signal 0.012

![PriorMED.PTMEDNAM](figures/var_priormed_ptmednam.png){width=100%}

|   Level |   n |   events | event%   |
|--------:|----:|---------:|:---------|
|       1 |  36 |       20 | 55.6%    |
|       2 |  75 |       46 | 61.3%    |
|       3 |  19 |       13 | 68.4%    |
|       4 |  87 |       48 | 55.2%    |
|       5 | 405 |      229 | 56.5%    |

(χ² p = 7.80e-01)


**PriorMED.PTMEDSTARTDAY** — Regimen start day (<= 99) · non-null 608, unique 589, C = 0.603 (higher → higher risk) · signal 0.103

![PriorMED.PTMEDSTARTDAY](figures/var_priormed_ptmedstartday.png){width=100%}

|   n |   missing |    min |   median |   max |     mean |     std |
|----:|----------:|-------:|---------:|------:|---------:|--------:|
| 608 |       538 | -13080 |    -2772 |   -20 | -3292.81 | 2305.39 |

**PriorMED.PTMEDENDDAY** — Regimen end day (<= 99; blank if > 99) · non-null 597, unique 545, C = 0.592 (higher → higher risk) · signal 0.092

![PriorMED.PTMEDENDDAY](figures/var_priormed_ptmedendday.png){width=100%}

|   n |   missing |    min |   median |   max |     mean |     std |
|----:|----------:|-------:|---------:|------:|---------:|--------:|
| 597 |       549 | -13080 |    -2285 |     3 | -2771.03 | 2337.63 |

**PriorMED.PTMEDSET** — Clinical setting · non-null 589, unique 3, C = 0.531 (higher → higher risk) · signal 0.031

![PriorMED.PTMEDSET](figures/var_priormed_ptmedset.png){width=100%}

| Level       |   n |   events | event%   |
|:------------|----:|---------:|:---------|
| adjuvant    | 478 |      267 | 55.9%    |
| neoadjuvant | 102 |       65 | 63.7%    |
| other       |   9 |        6 | 66.7%    |

(χ² p = 2.94e-01)


**PriorMED.PTMEDBRESP** — Best tumor response · non-null 264, unique 4, C = 0.525 (higher → higher risk) · signal 0.025

![PriorMED.PTMEDBRESP](figures/var_priormed_ptmedbresp.png){width=100%}

| Level               |   n |   events | event%   |
|:--------------------|----:|---------:|:---------|
| Complete Response   | 129 |       77 | 59.7%    |
| Partial Response    |  50 |       38 | 76.0%    |
| Stable Disease      |  52 |       30 | 57.7%    |
| Progressive Disease |  33 |       22 | 66.7%    |

(χ² p = 1.68e-01)


**PriorMED.PTMEDREAS** — Discontinuation reason · non-null 498, unique 2, C = 0.498 (higher → lower risk) · signal 0.002

![PriorMED.PTMEDREAS](figures/var_priormed_ptmedreas.png){width=100%}

| Level                   |   n |   events | event%   |
|:------------------------|----:|---------:|:---------|
| progression-induced     |  93 |       57 | 61.3%    |
| non-progression-induced | 405 |      241 | 59.5%    |

(χ² p = 8.42e-01)



### `PriorRAD` — 600 patients, 738 records (1.2/patient)

**PriorRAD.RADIOSTARTDAY** — Radiotherapy start day (<= 99) · non-null 578, unique 539, C = 0.586 (higher → higher risk) · signal 0.086

![PriorRAD.RADIOSTARTDAY](figures/var_priorrad_radiostartday.png){width=100%}

|   n |   missing |    min |   median |   max |     mean |     std |
|----:|----------:|-------:|---------:|------:|---------:|--------:|
| 578 |       568 | -14530 |    -2316 |     8 | -2924.33 | 2579.78 |

**PriorRAD.RADIOENDDAY** — Radiotherapy end day (<= 99) · non-null 561, unique 526, C = 0.590 (higher → higher risk) · signal 0.090

![PriorRAD.RADIOENDDAY](figures/var_priorrad_radioendday.png){width=100%}

|   n |   missing |    min |   median |   max |     mean |     std |
|----:|----------:|-------:|---------:|------:|---------:|--------:|
| 561 |       585 | -14530 |    -2307 |    41 | -2914.85 | 2578.12 |

**PriorRAD.RADIOSET** — Clinical setting · non-null 585, unique 3, C = 0.494 (higher → lower risk) · signal 0.006

![PriorRAD.RADIOSET](figures/var_priorrad_radioset.png){width=100%}

| Level       |   n |   events | event%   |
|:------------|----:|---------:|:---------|
| adjuvant    | 506 |      279 | 55.1%    |
| neoadjuvant |  10 |        6 | 60.0%    |
| other       |  69 |       39 | 56.5%    |

(χ² p = 9.35e-01)


**PriorRAD.RADIOLOC** — Irradiated anatomical site · non-null 600, unique 5, C = 0.526 (higher → higher risk) · signal 0.026

![PriorRAD.RADIOLOC](figures/var_priorrad_radioloc.png){width=100%}

| Level       |   n |   events | event%   |
|:------------|----:|---------:|:---------|
| Lymph nodes |  32 |       12 | 37.5%    |
| Breast      | 389 |      214 | 55.0%    |
| Brain       |   2 |        2 | 100.0%   |
| Thorax      | 106 |       64 | 60.4%    |
| Other       |  71 |       40 | 56.3%    |

(χ² p = 1.43e-01)



### `PriorSUR` — 725 patients, 909 records (1.3/patient)

**PriorSUR.SURGERYDAY** — Surgery day (<= 99) · non-null 719, unique 661, C = 0.553 (higher → higher risk) · signal 0.053

![PriorSUR.SURGERYDAY](figures/var_priorsur_surgeryday.png){width=100%}

|   n |   missing |    min |   median |   max |     mean |     std |
|----:|----------:|-------:|---------:|------:|---------:|--------:|
| 719 |       427 | -16570 |    -2423 |    -5 | -3131.01 | 2824.58 |

**PriorSUR.SURGERYRESIDIS** — Post-surgical residual disease · non-null 718, unique 4, C = 0.488 (higher → lower risk) · signal 0.012

![PriorSUR.SURGERYRESIDIS](figures/var_priorsur_surgeryresidis.png){width=100%}

| Level          |   n |   events | event%   |
|:---------------|----:|---------:|:---------|
| No             | 488 |      267 | 54.7%    |
| Yes            |  83 |       39 | 47.0%    |
| Not applicable |  12 |        8 | 66.7%    |
| Unknown        | 135 |       68 | 50.4%    |

(χ² p = 3.85e-01)



## Master catalogue (every baseline column, compact)

| Variable     | Meaning                                                      |    n |   unique | C     |   signal |
|:-------------|:-------------------------------------------------------------|-----:|---------:|:------|---------:|
| PROGRESSDAY  | TARGET: days from Baseline to progression/censoring (> 99)   | 1146 |      840 | 0.000 |    0.5   |
| PROGRESS     | TARGET: disease-progression event (1 = progressed, 0 = ri... | 1146 |        2 | 0.784 |    0.284 |
| METALOC4     | Metastatic involvement, masked anatomical site 4             | 1146 |        2 | 0.567 |    0.067 |
| AGEGROUP     | Baseline age bracket                                         | 1146 |        5 | 0.446 |    0.054 |
| HISTGRAD     | Histological tumor grade                                     | 1060 |        5 | 0.535 |    0.035 |
| THERAPY2     | Baseline therapy: non-steroidal aromatase inhibitor (Anas... | 1146 |        2 | 0.474 |    0.026 |
| CMCOUNT      | Concomitant-medication count (observation window)            | 1146 |       28 | 0.522 |    0.022 |
| THERAPY1     | Baseline therapy: SERD (Fulvestrant)                         | 1146 |        2 | 0.522 |    0.022 |
| STAGEINITDAY | Day of initial-diagnosis staging (<= 99)                     | 1146 |      784 | 0.519 |    0.019 |
| STAGEINIT    | AJCC breast-cancer stage at initial diagnosis                | 1092 |        7 | 0.482 |    0.018 |
| RECSTATUS2   | Tumor receptor status 2 (masked)                             | 1053 |        2 | 0.482 |    0.018 |
| SAECOUNT     | Serious Adverse Event count (observation window)             | 1146 |        9 | 0.515 |    0.015 |
| LOC          | Baseline locally-advanced disease indicator                  | 1142 |        2 | 0.486 |    0.014 |
| METALOC6     | Metastatic involvement, masked anatomical site 6             | 1146 |        2 | 0.488 |    0.012 |
| METALOC2     | Metastatic involvement, masked anatomical site 2             | 1146 |        2 | 0.511 |    0.011 |
| META         | Baseline metastatic disease indicator                        | 1138 |        2 | 0.511 |    0.011 |
| STAGEBSL     | AJCC breast-cancer stage at Baseline                         | 1136 |        7 | 0.510 |    0.01  |
| AEACNRIB     | Ribociclib adverse-event dose action (masked)                |  525 |        2 | 0.509 |    0.009 |
| METALOC5     | Metastatic involvement, masked anatomical site 5             | 1146 |        2 | 0.491 |    0.009 |
| CTCCOUNT     | CTCAE grade >=3 adverse-event count (observation window)     | 1146 |        9 | 0.508 |    0.008 |
| MHCOUNT      | Medical-history count (baseline)                             | 1146 |       17 | 0.493 |    0.007 |
| METALOC1     | Metastatic involvement, masked anatomical site 1             | 1146 |        2 | 0.493 |    0.007 |
| RECSTATUS3   | Tumor receptor status 3 (masked)                             | 1056 |        2 | 0.494 |    0.006 |
| ETHNIC       | Race / ethnicity                                             | 1146 |        5 | 0.505 |    0.005 |
| METALOC3     | Metastatic involvement, masked anatomical site 3             | 1146 |        2 | 0.504 |    0.004 |
| THERAPY3     | Baseline therapy: steroidal aromatase inhibitor (Exemestane) | 1146 |        2 | 0.503 |    0.003 |
| RECSTATUS1   | Tumor receptor status 1 (masked)                             | 1010 |        2 | 0.503 |    0.003 |
| THERAPY4     | Baseline therapy: chemotherapy                               | 1146 |        2 | 0.498 |    0.002 |
| MENOSTAT     | Baseline menopausal status                                   | 1135 |        2 | 0.498 |    0.002 |
| THERAPY5     | Baseline therapy: GnRH analogue (Goserelin)  [all-zero in... | 1146 |        1 | —     |    0     |
| STUDYTYPE    | Study type                                                   | 1146 |        1 | —     |    0     |
| USUBJID      | Patient ID (16-char lowercase hex)                           |    0 |        0 | —     |    0     |
