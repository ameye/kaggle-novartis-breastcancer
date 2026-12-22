"""Round 18 — domain-invariant "biological" feature set as a diverse second member.

The leaderboard #1 derives diversity from DISTINCT feature representations, not model families.
Their "compact biological" set drops schedule/recording counts and sparse MedDRA/ATC flags (protocol
artifacts that differ between trial and registry) and adds derived physiology (pulse pressure,
shock index, MAP, BMI, BSA), decoded metastasis grouping (METALOC4=liver, METALOC2=bone), de-novo vs
recurrent disease, disease-free interval, and recency decays. Build that set and screen two models
on it (CatBoost-AFT and discrete-hazard) as additional blend members — the diversity comes from the
FEATURES, so same-model-on-different-features should add what same-features-on-different-models
(rounds 7/17) could not.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import models  # noqa: E402
from common import rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

SEED = 42


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


def build_bio_features(train, tabs):
    b = train.set_index("USUBJID")
    ids = train["USUBJID"]
    F = pd.DataFrame(index=ids)
    F["age"] = b["AGEGROUP"].astype(float)
    F["age_young"] = (b["AGEGROUP"] <= 2).astype(float)
    F["age_old"] = (b["AGEGROUP"] >= 4).astype(float)
    F["premeno"] = (b["MENOSTAT"] == 1).astype(float)
    F["caucasian"] = (b["ETHNIC"] == 1).astype(float)
    F["stageinit"] = b["STAGEINIT"].astype(float)
    F["denovo"] = (b["STAGEINIT"] == 8).astype(float).where(b["STAGEINIT"].notna())
    F["recurrent"] = ((b["STAGEINIT"] < 8) & b["STAGEINIT"].notna()).astype(float)
    dx = (-b["STAGEINITDAY"]).clip(lower=0)
    F["dx_days"] = dx
    F["logdx"] = np.log1p(dx)
    F["meta"] = b["META"].astype(float)
    F["non_meta"] = (b["META"] == 0).astype(float)
    F["loc"] = b["LOC"].astype(float)
    ml = [f"METALOC{i}" for i in range(1, 7)]
    for i in range(1, 7):
        F[f"metaloc{i}"] = b[f"METALOC{i}"].astype(float)
    nmeta = b[ml].sum(axis=1, min_count=1)
    F["nmeta"] = nmeta
    F["liver_or_brain"] = ((b["METALOC4"] == 1) | (b["METALOC3"] == 1)).astype(float)
    F["bone_only"] = ((b["METALOC2"] == 1) & (nmeta == 1)).astype(float)
    F["liver_multi"] = ((b["METALOC4"] == 1) & (nmeta >= 2)).astype(float)
    F["visceral_cnt"] = b[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].sum(axis=1)
    for i in range(1, 4):
        F[f"rec{i}"] = b[f"RECSTATUS{i}"].astype(float)
    F["pr_neg"] = (b["RECSTATUS2"] == 0).astype(float).where(b["RECSTATUS2"].notna())
    grade = b["HISTGRAD"].where(b["HISTGRAD"] != 99)
    F["grade"] = grade
    F["high_grade"] = (grade >= 3).astype(float).where(grade.notna())
    F["rib1"] = (b["AEACNRIB"] == 1).astype(float)
    F["rib2"] = (b["AEACNRIB"] == 2).astype(float)
    for i in range(1, 5):
        F[f"ther{i}"] = b[f"THERAPY{i}"].astype(float)
    F["nther"] = b[[f"THERAPY{i}" for i in range(1, 6)]].sum(axis=1)
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        F[c.lower()] = b[c].astype(float)

    vs = tabs["VS"]
    if len(vs):
        h = vs.groupby("USUBJID")["HEIGHT"].median()
        vs = vs.copy()
        vs["BMI"] = vs["WEIGHT"] / (vs["USUBJID"].map(h) / 100.0) ** 2
        vs["PP"] = vs["SYSBP"] - vs["DIABP"]
        vs["MAP"] = vs["DIABP"] + (vs["SYSBP"] - vs["DIABP"]) / 3.0
        vs["SI"] = vs["HRTRATE"] / vs["SYSBP"].replace(0, np.nan)
        cols = ["HRTRATE", "SYSBP", "DIABP", "WEIGHT", "BMI", "PP", "MAP", "SI"]
        early = vs[vs["VSTESTDAY"] <= 14].groupby("USUBJID")[cols].median()
        late = vs[vs["VSTESTDAY"] >= 56].groupby("USUBJID")[cols].median()
        for c in cols:
            F[f"vs_{c}_base"] = early[c]
            F[f"vs_{c}_chg"] = late[c] - early[c]
        F["wpct_chg"] = 100 * (late["WEIGHT"] - early["WEIGHT"]) / early["WEIGHT"].replace(0, np.nan)

    ecog = tabs["ECOG"]
    if len(ecog):
        e0 = ecog[ecog["ECOGDAY"] <= 14].groupby("USUBJID")["ECOG"].median().reindex(F.index)
        e1 = ecog[ecog["ECOGDAY"] >= 56].groupby("USUBJID")["ECOG"].median().reindex(F.index)
        F["ecog_base"] = e0
        F["ecog_max"] = ecog.groupby("USUBJID")["ECOG"].max().reindex(F.index)
        F["ecog_worse"] = (e1 > e0).astype(float).where(e1.notna() & e0.notna())

    for qtab, qcols in [("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"])]:
        q = tabs[qtab]
        if len(q):
            q0 = q[q["QSDAY"] <= 14].groupby("USUBJID")[qcols].median()
            q1 = q[q["QSDAY"] >= 56].groupby("USUBJID")[qcols].median()
            for c in qcols:
                F[f"q{c}_base"] = q0[c]
                F[f"q{c}_chg"] = q1[c] - q0[c]

    ecg = tabs["ECG"]
    if len(ecg):
        ecg = ecg.copy()
        ecg["QTCF"] = ecg["QTCFTIME"].clip(300, 650)
        ecg["RR"] = ecg["RRINTERV"].clip(300, 1600)
        g0 = ecg[ecg["ECGDAY"] <= 14].groupby("USUBJID")[["QTCF", "RR", "EGHEARTRAT"]].median()
        g1 = ecg[ecg["ECGDAY"] >= 56].groupby("USUBJID")[["QTCF", "RR", "EGHEARTRAT"]].median()
        for c in ["QTCF", "RR", "EGHEARTRAT"]:
            F[f"ecg_{c}_base"] = g0[c]
            F[f"ecg_{c}_chg"] = g1[c] - g0[c]
        F["qtcat_max"] = ecg.groupby("USUBJID")["QTINTERCAT"].max()

    m = tabs["PriorMED"]
    if len(m):
        g = m.groupby("USUBJID")
        F["pm_n"] = g.size()
        F["pm_nclass"] = g["PTMEDNAM"].nunique()
        for k in range(1, 7):
            F[f"pm_cls{k}"] = (m["PTMEDNAM"] == k).groupby(m["USUBJID"]).sum()
        for k in (1, 2, 3):
            F[f"pm_set{k}"] = (m["PTMEDSET"] == k).groupby(m["USUBJID"]).sum()
        F["pm_prog"] = (m["PTMEDREAS"] == 1).groupby(m["USUBJID"]).sum()
        F["pm_pd"] = (m["PTMEDBRESP"] == 4).groupby(m["USUBJID"]).sum()
        F["pm_best_resp"] = g["PTMEDBRESP"].min()
        F["pm_first_start"] = g["PTMEDSTARTDAY"].min()
        F["pm_last_end"] = g["PTMEDENDDAY"].max()
        F["pm_last_start"] = g["PTMEDSTARTDAY"].max()
        F["pm_log_first"] = np.log1p((-F["pm_first_start"]).clip(lower=0))
        F["pm_log_last"] = np.log1p((-F["pm_last_end"]).clip(lower=0))
        F["pm_end_rec365"] = 1 / (1 + np.clip((-F["pm_last_end"]).fillna(1e6), 0, None) / 365.0)
        F["pm_start_rec730"] = 1 / (1 + np.clip((-F["pm_last_start"]).fillna(1e6), 0, None) / 730.0)
        F["pm_ongoing"] = (m["PTMEDENDDAY"].isna() | (m["PTMEDENDDAY"] > 0)).groupby(m["USUBJID"]).sum()
    r = tabs["PriorRAD"]
    if len(r):
        F["rad_n"] = r.groupby("USUBJID").size()
        F["rad_last_end"] = r.groupby("USUBJID")["RADIOENDDAY"].max()
        for k in range(1, 7):
            F[f"rad_loc{k}"] = (r["RADIOLOC"] == k).groupby(r["USUBJID"]).sum()
    s = tabs["PriorSUR"]
    if len(s):
        F["sur_n"] = s.groupby("USUBJID").size()
        F["sur_first"] = s.groupby("USUBJID")["SURGERYDAY"].min()
        F["sur_resid"] = (s["SURGERYRESIDIS"] == 1).groupby(s["USUBJID"]).sum()

    for c in F.columns:
        if c.startswith(("pm_n", "pm_cls", "pm_set", "pm_prog", "pm_pd", "pm_ongoing",
                         "rad_n", "rad_loc", "sur_n", "sur_resid")):
            F[c] = F[c].fillna(0.0)
    F["pm_first_over_dx"] = F["pm_log_first"] / F["logdx"].replace(0, np.nan)
    F["pm_last_over_dx"] = F["pm_log_last"] / F["logdx"].replace(0, np.nan)
    return F.astype(float)


def disc_haz(Xtr, Ttr, Etr, Xva, configs=((11, 4, 15.0), (47, 3, 18.0))):
    from catboost import CatBoostClassifier
    EDGES = np.array([0.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0, 1825.0, np.inf])
    W = np.array([1.2, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.5])
    days = np.asarray(Ttr, float) - 99.0
    person, iv = np.where(days[:, None] > EDGES[:-1])
    y = ((days[person] <= EDGES[iv + 1]) & (np.asarray(Etr, int)[person] == 1)).astype(int)
    Xp = np.column_stack([np.asarray(Xtr, float)[person], iv.astype(float)])
    K = len(EDGES) - 1
    Xpp = np.vstack([np.column_stack([np.asarray(Xva, float), np.full(len(Xva), k, float)]) for k in range(K)])
    acc = np.zeros(len(Xva), float)
    for sd, dp, l2 in configs:
        m = CatBoostClassifier(iterations=320, depth=dp, learning_rate=0.035, l2_leaf_reg=l2,
                               random_seed=sd, thread_count=4, verbose=False, allow_writing_files=False)
        m.fit(Xp, y)
        h = m.predict_proba(Xpp)[:, 1].reshape(K, len(Xva))
        S = np.cumprod(1.0 - np.clip(h, 1e-6, 1.0 - 1e-6), axis=0)
        acc += rank01(-np.sum(W[:, None] * S, axis=0)) / len(configs)
    return acc


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    proxy = trial_proxy_mask(X.index)
    folds = make_folds(t, e, 5, SEED)
    Xv = X.to_numpy(float)

    train = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
    tabs = {tt: pd.read_csv(ROOT / "data" / "train" / f"{tt}.csv", low_memory=False)
            for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
    bio = build_bio_features(train, tabs).reindex(X.index)
    B = bio.to_numpy(float)
    print(f"bio features {B.shape}")

    z = np.load(ROOT / "reports" / "models" / "exp_v5_mlp_blend42.npz")
    base = ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]
    oof5 = {k: z[k] for k in base}

    from exp_v11_panel import build_panel
    panel = build_panel(X.index)[["grade", "ER", "PR", "menostat", "age"]].to_numpy(float)
    panel_oof = np.zeros(len(t))
    for tr, va in folds:
        panel_oof[va] = models.coxnet_fit(panel[tr], t[tr], e[tr], panel[va],
                                          l1_ratio=P("coxnet")["l1_ratio"],
                                          alpha_min_ratio=P("coxnet")["alpha_min_ratio"])

    # CatBoost-AFT on bio set
    bio_cat = np.zeros(len(t))
    for tr, va in folds:
        bio_cat[va] = models.cat_aft(B[tr], t[tr], e[tr], B[va], **P("cat_aft"))
    c_bc = _c_index_one(bio_cat, t, e)

    # discrete-hazard on bio set
    bio_dh = np.zeros(len(t))
    for tr, va in folds:
        bio_dh[va] = disc_haz(B[tr], t[tr], e[tr], B[va])
    c_bd = _c_index_one(bio_dh, t, e)

    b6 = np.mean([rank01(oof5[k]) for k in base] + [rank01(panel_oof)], axis=0)
    print(f"bio cat-aft standalone {c_bc:.4f}; bio disc-haz standalone {c_bd:.4f} [{time.time()-t0:.0f}s]")
    print(f"6-model base       full {_c_index_one(b6, t, e):.4f} proxy {_c_index_one(b6[proxy], t[proxy], e[proxy]):.4f}")
    for name, extra in [("+bio_cat", bio_cat), ("+bio_disc", bio_dh),
                        ("+both", np.mean([rank01(bio_cat), rank01(bio_dh)], axis=0))]:
        b = np.mean([rank01(oof5[k]) for k in base] + [rank01(panel_oof), rank01(extra)], axis=0)
        print(f"6+{name:8s}   full {_c_index_one(b, t, e):.4f} proxy {_c_index_one(b[proxy], t[proxy], e[proxy]):.4f}")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v18_bio.npz",
                        bio_cat=bio_cat, bio_disc=bio_dh, proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
