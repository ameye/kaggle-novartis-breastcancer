"""Build notebook v7 from v6: add the domain-invariant "biological" feature set + CatBoost-AFT
member (round 18: +0.0037 full / +0.0043 proxy, all 5 seeds positive). v7 = v6 + bio member.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "novartis_breastcancer_v6.ipynb"
OUT = ROOT / "notebooks" / "novartis_breastcancer_v7.ipynb"

BIO_CELL = '''def build_bio_features(base, data_dir, split):
    """Domain-invariant 'biological' features: protocol artifacts (schedule/recording counts,
    sparse MedDRA/ATC flags, QRS/PR) dropped; derived physiology, metastasis grouping, de-novo vs
    recurrent disease, disease-free interval, recency decays and dx-normalised prior-therapy timing
    added. Same builder for train and test (no target usage)."""
    tabs = {tt: pd.read_csv(data_dir / split / f"{tt}.csv", low_memory=False)
            for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
    b = base.set_index("USUBJID")
    ids = base["USUBJID"]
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
'''

CELL28_V7 = '''def build_panel(raw, index):
    p = raw.set_index("USUBJID").loc[index]
    return pd.DataFrame({
        "grade": p["HISTGRAD"].replace(99, np.nan).astype(float),
        "ER": p["RECSTATUS1"].astype(float),
        "PR": p["RECSTATUS2"].astype(float),
        "menostat": p["MENOSTAT"].astype(float),
        "age": p["AGEGROUP"].astype(float),
    }, index=index)


t = y["PROGRESSDAY"].to_numpy(float)
e = y["PROGRESS"].to_numpy(int)
X = Xd.to_numpy(float)
P = build_panel(train_raw, Xd.index).to_numpy(float)   # 5-feature clinical panel (train)
B = build_bio_features(train_raw, DATA, "train").reindex(Xd.index).to_numpy(float)  # bio features
folds = make_folds(t, e, n_splits=5, seed=SEED)

oof = {"xgb_cox": np.zeros(len(X)), "xgb_aft": np.zeros(len(X))}
if HAVE_CATBOOST:
    oof["cat_aft"] = np.zeros(len(X))
    oof["bio"] = np.zeros(len(X))
if HAVE_SKSURV:
    oof["rsf"] = np.zeros(len(X))
    oof["coxnet"] = np.zeros(len(X))
    oof["panel"] = np.zeros(len(X))

for k, (tr, va) in enumerate(folds):
    oof["xgb_cox"][va] = xgb_cox_predict(X[tr], t[tr], e[tr], X[va])
    oof["xgb_aft"][va] = xgb_aft_predict(X[tr], t[tr], e[tr], X[va])
    if HAVE_CATBOOST:
        oof["cat_aft"][va] = cat_surv_aft_predict(X[tr], t[tr], e[tr], X[va])
        oof["bio"][va] = cat_surv_aft_predict(B[tr], t[tr], e[tr], B[va])
    if HAVE_SKSURV:
        oof["rsf"][va] = rsf_predict(X[tr], t[tr], e[tr], X[va])
        oof["coxnet"][va] = coxnet_predict(X[tr], t[tr], e[tr], X[va])
        oof["panel"][va] = coxnet_predict(P[tr], t[tr], e[tr], P[va])
    print(f"fold {k} done")

rk = lambda a: rankdata(a) / len(a)
for k, v in oof.items():
    print(f"{k:8s} OOF C = {c_index(v, t, e):.4f}")

blend_oof = np.mean([rk(v) for v in oof.values()], axis=0)
print(f"equal rank blend of {len(oof)} models: OOF C = {c_index(blend_oof, t, e):.4f} (best in 5-seed CV)")
'''

CELL31_V7 = '''Xte = Xted.to_numpy(float)
Pte = build_panel(test_raw, Xted.index).to_numpy(float)   # 5-feature clinical panel (test)
Bte = build_bio_features(test_raw, DATA, "test").reindex(Xted.index).to_numpy(float)  # bio (test)
test_study = test_raw.set_index("USUBJID").loc[Xted.index, "STUDYTYPE"].to_numpy()


def bagged_test_predict(model_fn, seeds=(SEED, 2025)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = model_fn(X[tr], t[tr], e[tr], Xte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


def panel_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = coxnet_predict(P[tr], t[tr], e[tr], Pte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


def bio_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = cat_surv_aft_predict(B[tr], t[tr], e[tr], Bte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


scores = {
    "xgb_cox": bagged_test_predict(xgb_cox_predict, seeds=(SEED, 2025)),
    "xgb_aft": bagged_test_predict(xgb_aft_predict, seeds=(SEED, 2025)),
}
if HAVE_CATBOOST:
    scores["cat_aft"] = bagged_test_predict(cat_surv_aft_predict, seeds=(SEED,))
    scores["bio"] = bio_bagged(seeds=(SEED,))
if HAVE_SKSURV:
    scores["rsf"] = bagged_test_predict(rsf_predict, seeds=(SEED,))
    scores["coxnet"] = bagged_test_predict(coxnet_predict, seeds=(SEED,))
    scores["panel"] = panel_bagged(seeds=(SEED,))


def stratum_rank_blend(score_dict, strata, weights=None):
    names = list(score_dict)
    w = np.ones(len(names)) / len(names) if weights is None else np.array(weights, float)
    vals, counts = np.unique(strata, return_counts=True)
    out = np.zeros(len(strata))
    if len(vals) > 1 and counts.min() >= 20:
        for s in vals:
            m = strata == s
            out[m] = sum(wi * rankdata(score_dict[n][m]) / m.sum() for n, wi in zip(names, w))
        return out
    return sum(wi * rankdata(score_dict[n]) / len(strata) for n, wi in zip(names, w))


pred = stratum_rank_blend(scores, test_study)
sub = pd.DataFrame({"USUBJID": Xted.index.to_numpy(), "prediction": pred})

ss_path = DATA / "sample_submission.csv"
if ss_path.exists():
    ss = pd.read_csv(ss_path)
    sub = ss[["USUBJID"]].merge(sub, on="USUBJID", how="left")

assert len(sub) == len(Xted), "row count must match test.csv"
assert sub["USUBJID"].is_unique, "duplicate USUBJID"
assert sub["prediction"].notna().all(), "missing predictions"
assert np.isfinite(sub["prediction"].to_numpy()).all(), "non-finite predictions"

sub.to_csv("submission.csv", index=False)
print("wrote submission.csv:", sub.shape, "| models:", list(scores))
print(sub.head(10).to_string(index=False))
'''

BIO_NOTE = """\n- **v7 — biological feature-set member.** A domain-invariant feature set (113 cols: protocol
  artifacts dropped, derived physiology + metastasis grouping + de-novo/recurrent + recency decays)
  fed to a CatBoost-AFT is added as a 7th equal-weight member. 5-seed paired deltas ALL positive:
  +0.0037 full / +0.0043 proxy (0.6382/0.6262 -> 0.6420/0.6305), std also shrinks. The diversity
  comes from the FEATURE SET, not the model family (leaderboard #1 strategy, validated locally).\n"""


def main():
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]

    oof_i = final_i = None
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "blend_oof = np.mean([rk(v) for v in oof.values()]" in src:
            oof_i = i
        if "def stratum_rank_blend" in src:
            final_i = i
    assert oof_i is not None and final_i is not None, (oof_i, final_i)

    # insert bio builder cell before the OOF cell
    bio = {"cell_type": "code", "execution_count": None, "metadata": {},
           "outputs": [], "source": BIO_CELL.splitlines(keepends=True)}
    cells.insert(oof_i, bio)
    oof_i += 1
    final_i += 1

    cells[oof_i]["source"] = CELL28_V7.splitlines(keepends=True)
    cells[final_i]["source"] = CELL31_V7.splitlines(keepends=True)

    cells[0]["source"] = [s.replace("v6", "v7").replace("(v6)", "(v7)") for s in cells[0]["source"]]
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 8"):
            c["source"] = c["source"] + BIO_NOTE.splitlines(keepends=True)
            break

    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    OUT.write_text(json.dumps(nb, indent=1))
    print("wrote", OUT, "| cells:", len(cells))

    script = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    (ROOT / "notebooks" / "_smoke_test_v7.py").write_text(script)
    print("wrote smoke-test script")


if __name__ == "__main__":
    main()
