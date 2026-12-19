"""Design matrix v3: hygiene, extra clinical/physiological blocks, and shift-safe options.

All feature construction is deterministic per patient (no target usage), so it can be applied
to train and test alike without leakage. Fitting only happens in the CV model wrappers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from build_features import build_datasets  # noqa: E402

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
