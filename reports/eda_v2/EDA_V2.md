# Novartis — Breast Cancer Progression Prediction · EDA v2 (dictionary-annotated)

**Train cohort:** 1146 patients (all `STUDYTYPE=2`, observational), **606 progression events** (52.9%), **median PFS 772 days**. Every variable below is annotated with its meaning and value labels from the official data dictionary.

> Reading the signal columns: **C** = univariate Harrell's C (0.5 = no signal; > 0.5 = higher value → higher progression risk, < 0.5 = protective). **signal** = |C − 0.5| (discriminative strength regardless of direction).

## 1 · Outcome (PROGRESS, PROGRESSDAY)

`PROGRESS` — TARGET: disease-progression event (1 = progressed, 0 = right-censored) · 606 events / 1146 = 52.9%. `PROGRESSDAY` — TARGET: days from Baseline to progression/censoring (> 99) · min 100, median 772, max 2515 days.

![Overall PFS](figures/km_overall.png)

**Kaplan–Meier median PFS = 1108 days** (raw median `PROGRESSDAY`, including censored follow-up, is 772 days).

## 2 · Demographics & disease

### 2.1 · demographics

| Variable   | Meaning                                                                 | Non-null         |   Unique |      C |   signal |
|:-----------|:------------------------------------------------------------------------|:-----------------|---------:|-------:|---------:|
| AGEGROUP   | Baseline age bracket  [1=<50; 2=50-<60; 3=60-<70; 4=70-<80; 5=>=80]     | 1146 (0.0% miss) |        5 | 0.4464 |    0.054 |
| ETHNIC     | Race / ethnicity  [1=Caucasian; 2=Black; 3=Asian; 97=Unknown; 98=Other] | 1146 (0.0% miss) |        5 | 0.5052 |    0.005 |
| MENOSTAT   | Baseline menopausal status  [1=pre-/perimenopausal; 2=postmenopausal]   | 1135 (1.0% miss) |        2 | 0.4976 |    0.002 |

**ETHNIC** — Race / ethnicity  [1=Caucasian; 2=Black; 3=Asian; 97=Unknown; 98=Other]  (χ² p = 5.03e-01)

|           |    n |   events |   event% |
|:----------|-----:|---------:|---------:|
| Caucasian | 1104 |      579 |     52.4 |
| Black     |    1 |        1 |    100   |
| Asian     |    4 |        3 |     75   |
| Unknown   |    7 |        5 |     71.4 |
| Other     |   30 |       18 |     60   |

**MENOSTAT** — Baseline menopausal status  [1=pre-/perimenopausal; 2=postmenopausal]  (χ² p = 3.73e-01)

|                     |    n |   events |   event% |
|:--------------------|-----:|---------:|---------:|
| pre-/perimenopausal |  119 |       68 |     57.1 |
| postmenopausal      | 1016 |      532 |     52.4 |

**AGEGROUP** — Baseline age bracket  [1=<50; 2=50-<60; 3=60-<70; 4=70-<80; 5=>=80]  (χ² p = 9.17e-05)

|        |   n |   events |   event% |
|:-------|----:|---------:|---------:|
| <50    | 107 |       60 |     56.1 |
| 50-<60 | 257 |      159 |     61.9 |
| 60-<70 | 343 |      189 |     55.1 |
| 70-<80 | 315 |      151 |     47.9 |
| >=80   | 124 |       47 |     37.9 |

### 2.2 · disease / stage / receptors

| Variable     | Meaning                                                                                                      | Non-null          |   Unique |      C |   signal |
|:-------------|:-------------------------------------------------------------------------------------------------------------|:------------------|---------:|-------:|---------:|
| METALOC4     | Metastatic involvement, masked anatomical site 4                                                             | 1146 (0.0% miss)  |        2 | 0.5666 |    0.067 |
| HISTGRAD     | Histological tumor grade  [1=well differentiated; 2=moderately; 3=poorly; 4=undifferentiated; 99=Unknown]    | 1060 (7.5% miss)  |        5 | 0.5346 |    0.035 |
| STAGEINITDAY | Day of initial-diagnosis staging (<= 99)                                                                     | 1146 (0.0% miss)  |      784 | 0.5194 |    0.019 |
| STAGEINIT    | AJCC breast-cancer stage at initial diagnosis  [0=0; 1=IA; 2=IB; 3=IIA; 4=IIB; 5=IIIA; 6=IIIB; 7=IIIC; 8=IV] | 1092 (4.7% miss)  |        7 | 0.4815 |    0.018 |
| RECSTATUS2   | Tumor receptor status 2 (masked)  [0=Negative; 1=Positive]                                                   | 1053 (8.1% miss)  |        2 | 0.4817 |    0.018 |
| LOC          | Baseline locally-advanced disease indicator                                                                  | 1142 (0.3% miss)  |        2 | 0.4856 |    0.014 |
| METALOC6     | Metastatic involvement, masked anatomical site 6                                                             | 1146 (0.0% miss)  |        2 | 0.4879 |    0.012 |
| META         | Baseline metastatic disease indicator                                                                        | 1138 (0.7% miss)  |        2 | 0.5108 |    0.011 |
| METALOC2     | Metastatic involvement, masked anatomical site 2                                                             | 1146 (0.0% miss)  |        2 | 0.5108 |    0.011 |
| STAGEBSL     | AJCC breast-cancer stage at Baseline  [0=0; 1=IA; 2=IB; 3=IIA; 4=IIB; 5=IIIA; 6=IIIB; 7=IIIC; 8=IV]          | 1136 (0.9% miss)  |        7 | 0.5103 |    0.01  |
| METALOC5     | Metastatic involvement, masked anatomical site 5                                                             | 1146 (0.0% miss)  |        2 | 0.4913 |    0.009 |
| METALOC1     | Metastatic involvement, masked anatomical site 1                                                             | 1146 (0.0% miss)  |        2 | 0.4927 |    0.007 |
| RECSTATUS3   | Tumor receptor status 3 (masked)  [0=Negative; 1=Positive]                                                   | 1056 (7.9% miss)  |        2 | 0.4939 |    0.006 |
| METALOC3     | Metastatic involvement, masked anatomical site 3                                                             | 1146 (0.0% miss)  |        2 | 0.504  |    0.004 |
| RECSTATUS1   | Tumor receptor status 1 (masked)  [0=Negative; 1=Positive]                                                   | 1010 (11.9% miss) |        2 | 0.5026 |    0.003 |

**STAGEINIT** — AJCC breast-cancer stage at initial diagnosis  [0=0; 1=IA; 2=IB; 3=IIA; 4=IIB; 5=IIIA; 6=IIIB; 7=IIIC; 8=IV]  (χ² p = 4.61e-01)

|      |   n |   events |   event% |
|:-----|----:|---------:|---------:|
| IA   | 119 |       64 |     53.8 |
| IIA  | 212 |      116 |     54.7 |
| IIB  | 157 |       90 |     57.3 |
| IIIA | 111 |       66 |     59.5 |
| IIIB |  37 |       17 |     45.9 |
| IIIC |  63 |       37 |     58.7 |
| IV   | 393 |      198 |     50.4 |

**STAGEBSL** — AJCC breast-cancer stage at Baseline  [0=0; 1=IA; 2=IB; 3=IIA; 4=IIB; 5=IIIA; 6=IIIB; 7=IIIC; 8=IV]  (χ² p = 3.84e-03)

|      |    n |   events |   event% |
|:-----|-----:|---------:|---------:|
| IA   |    1 |        0 |      0   |
| IIA  |    2 |        0 |      0   |
| IIB  |    3 |        0 |      0   |
| IIIA |    3 |        0 |      0   |
| IIIB |    9 |        1 |     11.1 |
| IIIC |    5 |        1 |     20   |
| IV   | 1113 |      602 |     54.1 |

**META** — Baseline metastatic disease indicator  (χ² p = 7.26e-05)

|    |    n |   events |   event% |
|---:|-----:|---------:|---------:|
|  0 |   22 |        2 |      9.1 |
|  1 | 1116 |      603 |     54   |

**LOC** — Baseline locally-advanced disease indicator  (χ² p = 3.64e-01)

|    |   n |   events |   event% |
|---:|----:|---------:|---------:|
|  0 | 309 |      171 |     55.3 |
|  1 | 833 |      434 |     52.1 |

**HISTGRAD** — Histological tumor grade  [1=well differentiated; 2=moderately; 3=poorly; 4=undifferentiated; 99=Unknown]  (χ² p = 6.73e-03)

|                     |   n |   events |   event% |
|:--------------------|----:|---------:|---------:|
| well differentiated |  75 |       31 |     41.3 |
| moderately          | 692 |      368 |     53.2 |
| poorly              | 277 |      162 |     58.5 |
| undifferentiated    |   5 |        4 |     80   |
| Unknown             |  11 |        2 |     18.2 |

**RECSTATUS1** — Tumor receptor status 1 (masked)  [0=Negative; 1=Positive]  (χ² p = 4.08e-01)

|          |   n |   events |   event% |
|:---------|----:|---------:|---------:|
| Negative | 980 |      529 |     54   |
| Positive |  30 |       19 |     63.3 |

**RECSTATUS2** — Tumor receptor status 2 (masked)  [0=Negative; 1=Positive]  (χ² p = 2.03e-02)

|          |   n |   events |   event% |
|:---------|----:|---------:|---------:|
| Negative | 135 |       86 |     63.7 |
| Positive | 918 |      483 |     52.6 |

**RECSTATUS3** — Tumor receptor status 3 (masked)  [0=Negative; 1=Positive]  (χ² p = 3.54e-01)

|          |    n |   events |   event% |
|:---------|-----:|---------:|---------:|
| Negative |   16 |       11 |     68.8 |
| Positive | 1040 |      561 |     53.9 |

**METALOC1** — Metastatic involvement, masked anatomical site 1  (χ² p = 5.91e-01)

|    |   n |   events |   event% |
|---:|----:|---------:|---------:|
|  0 | 865 |      453 |     52.4 |
|  1 | 281 |      153 |     54.4 |

**METALOC2** — Metastatic involvement, masked anatomical site 2  (χ² p = 2.38e-01)

|    |   n |   events |   event% |
|---:|----:|---------:|---------:|
|  0 | 399 |      201 |     50.4 |
|  1 | 747 |      405 |     54.2 |

**METALOC3** — Metastatic involvement, masked anatomical site 3  (χ² p = 6.67e-02)

|    |    n |   events |   event% |
|---:|-----:|---------:|---------:|
|  0 | 1134 |      596 |     52.6 |
|  1 |   12 |       10 |     83.3 |

**METALOC4** — Metastatic involvement, masked anatomical site 4  (χ² p = 1.47e-07)

|    |   n |   events |   event% |
|---:|----:|---------:|---------:|
|  0 | 924 |      453 |     49   |
|  1 | 222 |      153 |     68.9 |

**METALOC5** — Metastatic involvement, masked anatomical site 5  (χ² p = 9.17e-01)

|    |   n |   events |   event% |
|---:|----:|---------:|---------:|
|  0 | 841 |      446 |     53   |
|  1 | 305 |      160 |     52.5 |

**METALOC6** — Metastatic involvement, masked anatomical site 6  (χ² p = 3.40e-01)

|    |   n |   events |   event% |
|---:|----:|---------:|---------:|
|  0 | 898 |      482 |     53.7 |
|  1 | 248 |      124 |     50   |

![PFS by baseline AJCC stage](figures/km_stagebsl.png)

![PFS by histological grade](figures/km_histgrad.png)

## 3 · Baseline combination therapy (THERAPY1–5)

| Variable   | Meaning                                                                                  | Prevalence   | C      | event rate by value           |
|:-----------|:-----------------------------------------------------------------------------------------|:-------------|:-------|:------------------------------|
| THERAPY1   | Baseline therapy: SERD (Fulvestrant)                                                     | 238 (20.8%)  | 0.5221 | 0: 52%; 1: 58% (χ² p=8.9e-02) |
| THERAPY2   | Baseline therapy: non-steroidal aromatase inhibitor (Anastrozole/Letrozole)              | 870 (75.9%)  | 0.4742 | 0: 57%; 1: 51% (χ² p=1.1e-01) |
| THERAPY3   | Baseline therapy: steroidal aromatase inhibitor (Exemestane)                             | 61 (5.3%)    | 0.5032 | 0: 53%; 1: 49% (χ² p=6.4e-01) |
| THERAPY4   | Baseline therapy: chemotherapy                                                           | 15 (1.3%)    | 0.4981 | 0: 53%; 1: 33% (χ² p=2.1e-01) |
| THERAPY5   | Baseline therapy: GnRH analogue (Goserelin)  [all-zero in train; active for STUDYTYPE=1] | 0 (0.0%)     | —      |                               |

## 4 · Adverse events & medical history (SAE / CTC / MH)

### SAECOUNT — Serious Adverse Event count (observation window)

mean 0.24, median 0, max 8, 0.0% missing, univariate C = 0.5151 (signal 0.015); patients with ≥1 coded SOC: 154.

**Most prevalent SOC** (patients affected): SAESOC_2 (39), SAESOC_7 (35), SAESOC_16 (30), SAESOC_6 (23), SAESOC_10 (20), SAESOC_1 (17)

**Highest-signal SOC** (univariate): SAESOC_16 (0.033), SAESOC_7 (0.030), SAESOC_9 (0.020), SAESOC_17 (0.018), SAESOC_12 (0.014), SAESOC_2 (0.012)

**Highest-signal HLG** (univariate): SAEHLG_34 (0.026), SAEHLG_14 (0.022), SAEHLG_3 (0.020), SAEHLG_30 (0.018), SAEHLG_15 (0.016), SAEHLG_21 (0.015), SAEHLG_20 (0.015), SAEHLG_40 (0.012)

### CTCCOUNT — CTCAE grade >=3 adverse-event count (observation window)

mean 0.51, median 0, max 8, 0.0% missing, univariate C = 0.5079 (signal 0.008); patients with ≥1 coded SOC: 370.

**Most prevalent SOC** (patients affected): CTCSOC_7 (267), CTCSOC_1 (87), CTCSOC_16 (35), CTCSOC_2 (32), CTCSOC_6 (23), CTCSOC_10 (16)

**Highest-signal SOC** (univariate): CTCSOC_6 (0.013), CTCSOC_16 (0.013), CTCSOC_14 (0.012), CTCSOC_8 (0.009), CTCSOC_10 (0.008), CTCSOC_1 (0.008)

**Highest-signal HLG** (univariate): CTCHLG_11 (0.025), CTCHLG_10 (0.018), CTCHLG_18 (0.013), CTCHLG_21 (0.010), CTCHLG_6 (0.009), CTCHLG_5 (0.009), CTCHLG_12 (0.009), CTCHLG_19 (0.007)

### MHCOUNT — Medical-history count (baseline)

mean 2.49, median 2, max 20, 0.0% missing, univariate C = 0.4934 (signal 0.007); patients with ≥1 coded SOC: 917.

**Most prevalent SOC** (patients affected): MHSOC_5 (566), MHSOC_4 (285), MHSOC_21 (278), MHSOC_3 (248), MHSOC_23 (194), MHSOC_2 (153)

**Highest-signal SOC** (univariate): MHSOC_5 (0.023), MHSOC_3 (0.016), MHSOC_21 (0.015), MHSOC_20 (0.012), MHSOC_4 (0.011), MHSOC_24 (0.011)

**Highest-signal HLG** (univariate): MHHLG_10 (0.024), MHHLG_25 (0.017), MHHLG_15 (0.016), MHHLG_14 (0.009), MHHLG_11 (0.009), MHHLG_50 (0.007), MHHLG_20 (0.006), MHHLG_66 (0.006)

## 5 · Concomitant medication (CM)

`CMCOUNT` — Concomitant-medication count (observation window) · mean 4.71, median 4, max 45, C = 0.5222 (signal 0.022).

**Most prevalent ATC** (patients): CMATC_57 (1000), CMATC_1 (829), CMATC_12 (800), CMATC_59 (740), CMATC_23 (347), CMATC_20 (310), CMATC_37 (303), CMATC_62 (299)

**Highest-signal ATC**: CMATC_37 (0.031), CMATC_57 (0.029), CMATC_59 (0.025), CMATC_12 (0.014), CMATC_62 (0.014), CMATC_21 (0.007), CMATC_36 (0.006), CMATC_17 (0.005)

## 6 · Longitudinal tables

### 6.0 · `VS` — 1120 patients, 4632 records (mean 4.1/patient)

| Column    | Meaning                         | Non-null    |   Unique | range (min–med–max)   |      C |   signal |
|:----------|:--------------------------------|:------------|---------:|:----------------------|-------:|---------:|
| VSTESTDAY | Assessment day (<= 99)          | 4632 / 4632 |      128 | -75–31–99             | 0.4972 |    0.003 |
| HRTRATE   | Sitting heart rate (bpm)        | 3782 / 4632 |       84 | 41–76–140             | 0.5126 |    0.013 |
| DIABP     | Diastolic blood pressure (mmHg) | 3742 / 4632 |       73 | 42–80–136             | 0.5078 |    0.008 |
| SYSBP     | Systolic blood pressure (mmHg)  | 3742 / 4632 |      115 | 80–132–227            | 0.4704 |    0.03  |
| WEIGHT    | Body weight (kg)                | 4442 / 4632 |      460 | 39–71–150             | 0.489  |    0.011 |
| HEIGHT    | Body height (cm)                | 4491 / 4632 |       43 | 142–165–198           | 0.5101 |    0.01  |

### 6.1 · `ECOG` — 1041 patients, 4311 records (mean 4.1/patient)

| Column   | Meaning                                                                                                                         | Non-null    |   Unique | range (min–med–max)   |      C |   signal |
|:---------|:--------------------------------------------------------------------------------------------------------------------------------|:------------|---------:|:----------------------|-------:|---------:|
| ECOGDAY  | Assessment day (<= 99)                                                                                                          | 4311 / 4311 |      100 | 0–31–99               | 0.505  |    0.005 |
| ECOG     | Performance status  [0=fully active; 1=restricted strenuous; 2=ambulatory, no work; 3=limited self-care; 4=completely disabled] | 4311 / 4311 |        5 | 0–0–4                 | 0.5161 |    0.016 |

### 6.2 · `ECG` — 930 patients, 2324 records (mean 2.5/patient)

| Column     | Meaning                                                    | Non-null    |   Unique | range (min–med–max)   |      C |   signal |
|:-----------|:-----------------------------------------------------------|:------------|---------:|:----------------------|-------:|---------:|
| ECGDAY     | Recording day (<= 99)                                      | 2324 / 2324 |      152 | -236–15–99            | 0.4917 |    0.008 |
| QTCFTIME   | Fridericia heart-rate-corrected QT interval, QTcF (ms)     | 1680 / 2324 |      812 | 330–420–953           | 0.496  |    0.004 |
| QTINTERV   | Uncorrected QT interval (ms)                               | 2193 / 2324 |      185 | 266–392–534           | 0.4756 |    0.024 |
| QTINTERCAT | QT interval category  [1=<480 ms; 2=480-500 ms; 3=>500 ms] | 2193 / 2324 |        3 | 1–1–3                 | 0.5001 |    0     |
| QRSINTERV  | QRS duration (ms) [always missing for STUDYTYPE=1]         | 2163 / 2324 |      118 | 7–88–456              | 0.4923 |    0.008 |
| PRINTERV   | PR/PQ interval (ms) [always missing for STUDYTYPE=1]       | 1995 / 2324 |      142 | 50–154–882            | 0.4673 |    0.033 |
| RRINTERV   | RR interval between consecutive beats (ms)                 | 1686 / 2324 |      524 | 105–802–1680          | 0.4607 |    0.039 |
| EGHEARTRAT | ECG-derived ventricular heart rate (bpm)                   | 2258 / 2324 |       78 | 42–75–146             | 0.5257 |    0.026 |

### 6.3 · `QS1` — 889 patients, 1336 records (mean 1.5/patient)

| Column   | Meaning                                               | Non-null    |   Unique | range (min–med–max)   |      C |   signal |
|:---------|:------------------------------------------------------|:------------|---------:|:----------------------|-------:|---------:|
| QSDAY    | Questionnaire completion day (<= 99)                  | 1336 / 1336 |       89 | -21–17–99             | 0.4732 |    0.027 |
| SCORE1   | EORTC QLQ-C30 global health / QoL (higher = better)   | 1308 / 1336 |       13 | 0–58–100              | 0.4632 |    0.037 |
| SCORE2   | EORTC QLQ-C30 functional summary (higher = better)    | 1336 / 1336 |       97 | 0–67–100              | 0.4601 |    0.04  |
| SCORE3   | EORTC QLQ-C30 symptom burden (higher = more symptoms) | 1335 / 1336 |       82 | 0–25–94               | 0.5305 |    0.03  |

### 6.4 · `QS2` — 887 patients, 1335 records (mean 1.5/patient)

| Column   | Meaning                                                               | Non-null    |   Unique | range (min–med–max)   |      C |   signal |
|:---------|:----------------------------------------------------------------------|:------------|---------:|:----------------------|-------:|---------:|
| QSDAY    | Questionnaire completion day (<= 99)                                  | 1335 / 1335 |       90 | -35–15–99             | 0.4723 |    0.028 |
| SCORE4   | EORTC QLQ-BR23 breast-cancer symptom summary (higher = more symptoms) | 1333 / 1335 |       84 | 0–21–85               | 0.5288 |    0.029 |
| SCORE5   | EORTC QLQ-BR23 disease-specific functional summary (higher = better)  | 1327 / 1335 |       69 | 0–61–100              | 0.4571 |    0.043 |

### 6.5 · `PriorMED` — 622 patients, 1180 records (mean 1.9/patient)

| Column        | Meaning                                                                                                 | Non-null    |   Unique | range (min–med–max)   |      C |   signal |
|:--------------|:--------------------------------------------------------------------------------------------------------|:------------|---------:|:----------------------|-------:|---------:|
| PTMEDNAM      | Prior systemic drug class (masked 1-6)                                                                  | 1180 / 1180 |        5 | 1–4–5                 | 0.4934 |    0.007 |
| PTMEDSTARTDAY | Regimen start day (<= 99)                                                                               | 1155 / 1180 |     1056 | -13078–-2577–-20      | 0.6037 |    0.104 |
| PTMEDENDDAY   | Regimen end day (<= 99; blank if > 99)                                                                  | 1126 / 1180 |      957 | -13078–-1848–78       | 0.5771 |    0.077 |
| PTMEDSET      | Clinical setting  [1=adjuvant; 2=neoadjuvant; 3=other]                                                  | 1111 / 1180 |        3 | 1–1–3                 | 0.5293 |    0.029 |
| PTMEDBRESP    | Best tumor response  [1=Complete Response; 2=Partial Response; 3=Stable Disease; 4=Progressive Disease] | 433 / 1180  |        4 | 1–2–4                 | 0.5364 |    0.036 |
| PTMEDREAS     | Discontinuation reason  [1=progression-induced; 2=non-progression-induced]                              | 913 / 1180  |        2 | 1–2–2                 | 0.4691 |    0.031 |

### 6.6 · `PriorRAD` — 600 patients, 738 records (mean 1.2/patient)

| Column        | Meaning                                                                                      | Non-null   |   Unique | range (min–med–max)   |      C |   signal |
|:--------------|:---------------------------------------------------------------------------------------------|:-----------|---------:|:----------------------|-------:|---------:|
| RADIOSTARTDAY | Radiotherapy start day (<= 99)                                                               | 713 / 738  |      581 | -14534–-2178–8        | 0.586  |    0.086 |
| RADIOENDDAY   | Radiotherapy end day (<= 99)                                                                 | 694 / 738  |      567 | -14534–-2153–41       | 0.5897 |    0.09  |
| RADIOSET      | Clinical setting  [1=adjuvant; 2=neoadjuvant; 3=other]                                       | 720 / 738  |        3 | 1–1–3                 | 0.4945 |    0.006 |
| RADIOLOC      | Irradiated anatomical site  [1=Lymph nodes; 2=Breast; 3=Brain; 4=Thorax; 5=Abdomen; 6=Other] | 738 / 738  |        5 | 1–2–6                 | 0.5264 |    0.026 |

### 6.7 · `PriorSUR` — 725 patients, 909 records (mean 1.3/patient)

| Column         | Meaning                                                                      | Non-null   |   Unique | range (min–med–max)   |      C |   signal |
|:---------------|:-----------------------------------------------------------------------------|:-----------|---------:|:----------------------|-------:|---------:|
| SURGERYDAY     | Surgery day (<= 99)                                                          | 903 / 909  |      795 | -16574–-2280–-5       | 0.5528 |    0.053 |
| SURGERYRESIDIS | Post-surgical residual disease  [0=No; 1=Yes; 98=Not applicable; 99=Unknown] | 898 / 909  |        4 | 0–0–99                | 0.4883 |    0.012 |

## 7 · Master variable catalogue (every baseline column)

Every `train.csv` column with its dictionary meaning, missingness, cardinality, univariate signal. Indexed SOC/HLG/ATC blocks are summarised above (§4–§5) and not repeated row-by-row.

| Variable     | Meaning                                                                     |    n | % missing   |   unique | C      |   signal |
|:-------------|:----------------------------------------------------------------------------|-----:|:------------|---------:|:-------|---------:|
| PROGRESSDAY  | TARGET: days from Baseline to progression/censoring (> 99)                  | 1146 | 0.0%        |      840 | 0.0002 |    0.5   |
| PROGRESS     | TARGET: disease-progression event (1 = progressed, 0 = right-censored)      | 1146 | 0.0%        |        2 | 0.7844 |    0.284 |
| METALOC4     | Metastatic involvement, masked anatomical site 4                            | 1146 | 0.0%        |        2 | 0.5666 |    0.067 |
| AGEGROUP     | Baseline age bracket                                                        | 1146 | 0.0%        |        5 | 0.4464 |    0.054 |
| HISTGRAD     | Histological tumor grade                                                    | 1060 | 7.5%        |        5 | 0.5346 |    0.035 |
| THERAPY2     | Baseline therapy: non-steroidal aromatase inhibitor (Anastrozole/Letrozole) | 1146 | 0.0%        |        2 | 0.4742 |    0.026 |
| CMCOUNT      | Concomitant-medication count (observation window)                           | 1146 | 0.0%        |       28 | 0.5222 |    0.022 |
| THERAPY1     | Baseline therapy: SERD (Fulvestrant)                                        | 1146 | 0.0%        |        2 | 0.5221 |    0.022 |
| STAGEINITDAY | Day of initial-diagnosis staging (<= 99)                                    | 1146 | 0.0%        |      784 | 0.5194 |    0.019 |
| STAGEINIT    | AJCC breast-cancer stage at initial diagnosis                               | 1092 | 4.7%        |        7 | 0.4815 |    0.018 |
| RECSTATUS2   | Tumor receptor status 2 (masked)                                            | 1053 | 8.1%        |        2 | 0.4817 |    0.018 |
| SAECOUNT     | Serious Adverse Event count (observation window)                            | 1146 | 0.0%        |        9 | 0.5151 |    0.015 |
| LOC          | Baseline locally-advanced disease indicator                                 | 1142 | 0.3%        |        2 | 0.4856 |    0.014 |
| METALOC6     | Metastatic involvement, masked anatomical site 6                            | 1146 | 0.0%        |        2 | 0.4879 |    0.012 |
| METALOC2     | Metastatic involvement, masked anatomical site 2                            | 1146 | 0.0%        |        2 | 0.5108 |    0.011 |
| META         | Baseline metastatic disease indicator                                       | 1138 | 0.7%        |        2 | 0.5108 |    0.011 |
| STAGEBSL     | AJCC breast-cancer stage at Baseline                                        | 1136 | 0.9%        |        7 | 0.5103 |    0.01  |
| AEACNRIB     | Ribociclib adverse-event dose action (masked)                               |  525 | 54.2%       |        2 | 0.5085 |    0.009 |
| METALOC5     | Metastatic involvement, masked anatomical site 5                            | 1146 | 0.0%        |        2 | 0.4913 |    0.009 |
| CTCCOUNT     | CTCAE grade >=3 adverse-event count (observation window)                    | 1146 | 0.0%        |        9 | 0.5079 |    0.008 |
| MHCOUNT      | Medical-history count (baseline)                                            | 1146 | 0.0%        |       17 | 0.4934 |    0.007 |
| METALOC1     | Metastatic involvement, masked anatomical site 1                            | 1146 | 0.0%        |        2 | 0.4927 |    0.007 |
| RECSTATUS3   | Tumor receptor status 3 (masked)                                            | 1056 | 7.9%        |        2 | 0.4939 |    0.006 |
| ETHNIC       | Race / ethnicity                                                            | 1146 | 0.0%        |        5 | 0.5052 |    0.005 |
| METALOC3     | Metastatic involvement, masked anatomical site 3                            | 1146 | 0.0%        |        2 | 0.5040 |    0.004 |
| THERAPY3     | Baseline therapy: steroidal aromatase inhibitor (Exemestane)                | 1146 | 0.0%        |        2 | 0.5032 |    0.003 |
| RECSTATUS1   | Tumor receptor status 1 (masked)                                            | 1010 | 11.9%       |        2 | 0.5026 |    0.003 |
| THERAPY4     | Baseline therapy: chemotherapy                                              | 1146 | 0.0%        |        2 | 0.4981 |    0.002 |
| MENOSTAT     | Baseline menopausal status                                                  | 1135 | 1.0%        |        2 | 0.4976 |    0.002 |
| THERAPY5     | Baseline therapy: GnRH analogue (Goserelin)                                 | 1146 | 0.0%        |        1 | —      |    0     |
| STUDYTYPE    | Study type                                                                  | 1146 | 0.0%        |        1 | —      |    0     |
| USUBJID      | Patient ID (16-char lowercase hex)                                          |    0 | 100.0%      |        0 | —      |    0     |
