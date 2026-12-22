"""Official data dictionary for the Novartis breast-cancer competition, as structured data.

Source: the competition Data tab (fetched 2026-12-20). Every column is annotated with its meaning,
value labels where coded, and a kind tag (id / cat / ord / count / cont / bin / target). Used by the
EDA and available to the modelling code so every variable is self-describing.
"""

# ---- baseline train.csv columns (295 incl. USUBJID + 2 targets) --------------------------------
BASELINE = {
    "USUBJID":      {"meaning": "Patient ID (16-char lowercase hex)", "kind": "id"},
    "STUDYTYPE":    {"meaning": "Study type", "kind": "cat",
                     "labels": {1: "interventional trial", 2: "observational registry"}},
    "ETHNIC":       {"meaning": "Race / ethnicity", "kind": "cat",
                     "labels": {1: "Caucasian", 2: "Black", 3: "Asian", 97: "Unknown", 98: "Other"}},
    "MENOSTAT":     {"meaning": "Baseline menopausal status", "kind": "cat",
                     "labels": {1: "pre-/perimenopausal", 2: "postmenopausal"}},
    "AGEGROUP":     {"meaning": "Baseline age bracket", "kind": "ord",
                     "labels": {1: "<50", 2: "50-<60", 3: "60-<70", 4: "70-<80", 5: ">=80"}},
    "STAGEINIT":    {"meaning": "AJCC breast-cancer stage at initial diagnosis", "kind": "ord",
                     "labels": {0: "0", 1: "IA", 2: "IB", 3: "IIA", 4: "IIB", 5: "IIIA", 6: "IIIB", 7: "IIIC", 8: "IV"}},
    "STAGEINITDAY": {"meaning": "Day of initial-diagnosis staging (<= 99)", "kind": "cont"},
    "STAGEBSL":     {"meaning": "AJCC breast-cancer stage at Baseline", "kind": "ord",
                     "labels": {0: "0", 1: "IA", 2: "IB", 3: "IIA", 4: "IIB", 5: "IIIA", 6: "IIIB", 7: "IIIC", 8: "IV"}},
    "META":         {"meaning": "Baseline metastatic disease indicator", "kind": "bin"},
    "LOC":          {"meaning": "Baseline locally-advanced disease indicator", "kind": "bin"},
    "RECSTATUS1":   {"meaning": "Tumor receptor status 1 (masked)", "kind": "bin", "labels": {0: "Negative", 1: "Positive"}},
    "RECSTATUS2":   {"meaning": "Tumor receptor status 2 (masked)", "kind": "bin", "labels": {0: "Negative", 1: "Positive"}},
    "RECSTATUS3":   {"meaning": "Tumor receptor status 3 (masked)", "kind": "bin", "labels": {0: "Negative", 1: "Positive"}},
    "HISTGRAD":     {"meaning": "Histological tumor grade", "kind": "ord",
                     "labels": {1: "well differentiated", 2: "moderately", 3: "poorly", 4: "undifferentiated", 99: "Unknown"}},
    "AEACNRIB":     {"meaning": "Ribociclib adverse-event dose action (masked)", "kind": "cat",
                     "labels": {1.0: "1", 2.0: "2", "": "none recorded"}},
    "SAECOUNT":     {"meaning": "Serious Adverse Event count (observation window)", "kind": "count"},
    "CTCCOUNT":     {"meaning": "CTCAE grade >=3 adverse-event count (observation window)", "kind": "count"},
    "MHCOUNT":      {"meaning": "Medical-history count (baseline)", "kind": "count"},
    "CMCOUNT":      {"meaning": "Concomitant-medication count (observation window)", "kind": "count"},
    "THERAPY1":     {"meaning": "Baseline therapy: SERD (Fulvestrant)", "kind": "bin"},
    "THERAPY2":     {"meaning": "Baseline therapy: non-steroidal aromatase inhibitor (Anastrozole/Letrozole)", "kind": "bin"},
    "THERAPY3":     {"meaning": "Baseline therapy: steroidal aromatase inhibitor (Exemestane)", "kind": "bin"},
    "THERAPY4":     {"meaning": "Baseline therapy: chemotherapy", "kind": "bin"},
    "THERAPY5":     {"meaning": "Baseline therapy: GnRH analogue (Goserelin)  [all-zero in train; active for STUDYTYPE=1]", "kind": "bin"},
    "PROGRESS":     {"meaning": "TARGET: disease-progression event (1 = progressed, 0 = right-censored)", "kind": "target"},
    "PROGRESSDAY":  {"meaning": "TARGET: days from Baseline to progression/censoring (> 99)", "kind": "target"},
}

for i in range(1, 7):
    BASELINE[f"METALOC{i}"] = {"meaning": f"Metastatic involvement, masked anatomical site {i}", "kind": "bin"}

# MedDRA / ATC indexed count blocks (masked indices)
for i in range(1, 18):
    BASELINE[f"SAESOC_{i}"] = {"meaning": f"SAE count, MedDRA System Organ Class (masked index {i})", "kind": "count"}
for i in range(1, 42):
    BASELINE[f"SAEHLG_{i}"] = {"meaning": f"SAE count, MedDRA High-Level Group (masked index {i})", "kind": "count"}
for i in range(1, 18):
    BASELINE[f"CTCSOC_{i}"] = {"meaning": f"CTCAE grade>=3 count, MedDRA SOC (masked index {i})", "kind": "count"}
for i in range(1, 26):
    BASELINE[f"CTCHLG_{i}"] = {"meaning": f"CTCAE grade>=3 count, MedDRA HLG (masked index {i})", "kind": "count"}
for i in range(1, 25):
    BASELINE[f"MHSOC_{i}"] = {"meaning": f"Medical-history count, MedDRA SOC (masked index {i})", "kind": "count"}
for i in range(1, 73):
    BASELINE[f"MHHLG_{i}"] = {"meaning": f"Medical-history count, MedDRA HLG (masked index {i})", "kind": "count"}
for i in range(1, 71):
    BASELINE[f"CMATC_{i}"] = {"meaning": f"Concomitant-medication count, WHO ATC code (masked index {i})", "kind": "count"}

# ---- longitudinal tables ------------------------------------------------------------------------
LONG = {
    "VS": {
        "VSTESTDAY": {"meaning": "Assessment day (<= 99)", "kind": "day"},
        "HRTRATE":   {"meaning": "Sitting heart rate (bpm)", "kind": "cont"},
        "DIABP":     {"meaning": "Diastolic blood pressure (mmHg)", "kind": "cont"},
        "SYSBP":     {"meaning": "Systolic blood pressure (mmHg)", "kind": "cont"},
        "WEIGHT":    {"meaning": "Body weight (kg)", "kind": "cont"},
        "HEIGHT":    {"meaning": "Body height (cm)", "kind": "cont"},
    },
    "ECOG": {
        "ECOGDAY": {"meaning": "Assessment day (<= 99)", "kind": "day"},
        "ECOG":    {"meaning": "Performance status", "kind": "ord",
                    "labels": {0: "fully active", 1: "restricted strenuous", 2: "ambulatory, no work", 3: "limited self-care", 4: "completely disabled"}},
    },
    "ECG": {
        "ECGDAY":      {"meaning": "Recording day (<= 99)", "kind": "day"},
        "QTCFTIME":    {"meaning": "Fridericia heart-rate-corrected QT interval, QTcF (ms)", "kind": "cont"},
        "QTINTERV":    {"meaning": "Uncorrected QT interval (ms)", "kind": "cont"},
        "QTINTERCAT":  {"meaning": "QT interval category", "kind": "ord",
                        "labels": {1: "<480 ms", 2: "480-500 ms", 3: ">500 ms"}},
        "QRSINTERV":   {"meaning": "QRS duration (ms) [always missing for STUDYTYPE=1]", "kind": "cont"},
        "PRINTERV":    {"meaning": "PR/PQ interval (ms) [always missing for STUDYTYPE=1]", "kind": "cont"},
        "RRINTERV":    {"meaning": "RR interval between consecutive beats (ms)", "kind": "cont"},
        "EGHEARTRAT":  {"meaning": "ECG-derived ventricular heart rate (bpm)", "kind": "cont"},
    },
    "QS1": {
        "QSDAY":  {"meaning": "Questionnaire completion day (<= 99)", "kind": "day"},
        "SCORE1": {"meaning": "EORTC QLQ-C30 global health / QoL (higher = better)", "kind": "cont"},
        "SCORE2": {"meaning": "EORTC QLQ-C30 functional summary (higher = better)", "kind": "cont"},
        "SCORE3": {"meaning": "EORTC QLQ-C30 symptom burden (higher = more symptoms)", "kind": "cont"},
    },
    "QS2": {
        "QSDAY":  {"meaning": "Questionnaire completion day (<= 99)", "kind": "day"},
        "SCORE4": {"meaning": "EORTC QLQ-BR23 breast-cancer symptom summary (higher = more symptoms)", "kind": "cont"},
        "SCORE5": {"meaning": "EORTC QLQ-BR23 disease-specific functional summary (higher = better)", "kind": "cont"},
    },
    "PriorMED": {
        "PTMEDNAM":      {"meaning": "Prior systemic drug class (masked 1-6)", "kind": "cat"},
        "PTMEDSTARTDAY": {"meaning": "Regimen start day (<= 99)", "kind": "day"},
        "PTMEDENDDAY":   {"meaning": "Regimen end day (<= 99; blank if > 99)", "kind": "day"},
        "PTMEDSET":      {"meaning": "Clinical setting", "kind": "cat",
                          "labels": {1: "adjuvant", 2: "neoadjuvant", 3: "other"}},
        "PTMEDBRESP":    {"meaning": "Best tumor response", "kind": "ord",
                          "labels": {1: "Complete Response", 2: "Partial Response", 3: "Stable Disease", 4: "Progressive Disease"}},
        "PTMEDREAS":     {"meaning": "Discontinuation reason", "kind": "cat",
                          "labels": {1: "progression-induced", 2: "non-progression-induced"}},
    },
    "PriorRAD": {
        "RADIOSTARTDAY": {"meaning": "Radiotherapy start day (<= 99)", "kind": "day"},
        "RADIOENDDAY":   {"meaning": "Radiotherapy end day (<= 99)", "kind": "day"},
        "RADIOSET":      {"meaning": "Clinical setting", "kind": "cat",
                          "labels": {1: "adjuvant", 2: "neoadjuvant", 3: "other"}},
        "RADIOLOC":      {"meaning": "Irradiated anatomical site", "kind": "cat",
                          "labels": {1: "Lymph nodes", 2: "Breast", 3: "Brain", 4: "Thorax", 5: "Abdomen", 6: "Other"}},
    },
    "PriorSUR": {
        "SURGERYDAY":     {"meaning": "Surgery day (<= 99)", "kind": "day"},
        "SURGERYRESIDIS": {"meaning": "Post-surgical residual disease", "kind": "ord",
                           "labels": {0: "No", 1: "Yes", 98: "Not applicable", 99: "Unknown"}},
    },
}


def baseline_meta(col: str) -> dict:
    """Dictionary entry for a baseline column (empty dict if unknown)."""
    return BASELINE.get(col, {"meaning": col, "kind": "unknown"})


def long_meta(table: str, col: str) -> dict:
    return LONG.get(table, {}).get(col, {"meaning": col, "kind": "unknown"})


def meaning_baseline(col: str) -> str:
    m = BASELINE.get(col, {})
    s = m.get("meaning", col)
    labs = m.get("labels")
    if labs:
        s += "  [" + "; ".join(f"{k}={v}" for k, v in labs.items()) + "]"
    return s


def meaning_long(table: str, col: str) -> str:
    m = LONG.get(table, {}).get(col, {})
    s = m.get("meaning", col)
    labs = m.get("labels")
    if labs:
        s += "  [" + "; ".join(f"{k}={v}" for k, v in labs.items()) + "]"
    return s
