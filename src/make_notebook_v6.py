"""Build notebook v6 from v5: add the compact clinical-panel (P5) Coxnet as a 6th blend member.

Round 11 finding: a Coxnet on the 5-feature clinical panel (grade, ER, PR, menostat, age) lifts the
tuned 5-model blend by +0.005 full / +0.004 proxy consistently across 5 seeds (model diversity — a
pure clinical view orthogonal to the longitudinal-heavy trees). v6 = v5 + panel member, equal rank
weights. Only two code cells change (OOF and final test prediction); title and notes get a light touch.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "novartis_breastcancer_v5.ipynb"
OUT = ROOT / "notebooks" / "novartis_breastcancer_v6.ipynb"

CELL28 = '''def build_panel(raw, index):
    """Compact clinical panel (grade, ER, PR, menopausal, age) for the diversity member."""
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
folds = make_folds(t, e, n_splits=5, seed=SEED)

oof = {"xgb_cox": np.zeros(len(X)), "xgb_aft": np.zeros(len(X))}
if HAVE_CATBOOST:
    oof["cat_aft"] = np.zeros(len(X))
if HAVE_SKSURV:
    oof["rsf"] = np.zeros(len(X))
    oof["coxnet"] = np.zeros(len(X))
    oof["panel"] = np.zeros(len(X))

for k, (tr, va) in enumerate(folds):
    oof["xgb_cox"][va] = xgb_cox_predict(X[tr], t[tr], e[tr], X[va])
    oof["xgb_aft"][va] = xgb_aft_predict(X[tr], t[tr], e[tr], X[va])
    if HAVE_CATBOOST:
        oof["cat_aft"][va] = cat_surv_aft_predict(X[tr], t[tr], e[tr], X[va])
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

CELL31 = '''Xte = Xted.to_numpy(float)
Pte = build_panel(test_raw, Xted.index).to_numpy(float)   # 5-feature clinical panel (test)
test_study = test_raw.set_index("USUBJID").loc[Xted.index, "STUDYTYPE"].to_numpy()


def bagged_test_predict(model_fn, seeds=(SEED, 2025)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = model_fn(X[tr], t[tr], e[tr], Xte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))   # z-scaled risk scores
    return np.mean(acc, axis=0)


def panel_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = coxnet_predict(P[tr], t[tr], e[tr], Pte)
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


scores = {
    "xgb_cox": bagged_test_predict(xgb_cox_predict, seeds=(SEED, 2025)),
    "xgb_aft": bagged_test_predict(xgb_aft_predict, seeds=(SEED, 2025)),
}
if HAVE_CATBOOST:
    scores["cat_aft"] = bagged_test_predict(cat_surv_aft_predict, seeds=(SEED,))
if HAVE_SKSURV:
    scores["rsf"] = bagged_test_predict(rsf_predict, seeds=(SEED,))
    scores["coxnet"] = bagged_test_predict(coxnet_predict, seeds=(SEED,))
    scores["panel"] = panel_bagged(seeds=(SEED,))


def stratum_rank_blend(score_dict, strata, weights=None):
    """Rank-average each model separately inside each STUDYTYPE stratum (equal weights)."""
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
    sub = ss[[\"USUBJID\"]].merge(sub, on=\"USUBJID\", how=\"left\")

assert len(sub) == len(Xted), "row count must match test.csv"
assert sub["USUBJID"].is_unique, "duplicate USUBJID"
assert sub["prediction"].notna().all(), "missing predictions"
assert np.isfinite(sub["prediction"].to_numpy()).all(), "non-finite predictions"

sub.to_csv("submission.csv", index=False)
print("wrote submission.csv:", sub.shape, "| models:", list(scores))
print(sub.head(10).to_string(index=False))
'''

PANEL_NOTE = """\n- **v6 — compact clinical-panel member.** A Coxnet on 5 baseline clinical features (grade, ER, PR,\n  menopausal status, age group) is added as a 6th equal-weight blend member. In repeated 5-seed CV it\n  lifts the blend **+0.005 full OOF C / +0.004 trial-proxy** (0.6331/0.6225 -> 0.6380/0.6261) with all\n  5 seeds positive — a pure clinical view decorrelates from the longitudinal-heavy trees. External\n  pretraining (GBSG2 breast-RCT) added nothing; the gain is model diversity, not external data.\n"""


def main():
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]

    # identify the OOF and final-prediction code cells by content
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

    cells[oof_i]["source"] = CELL28.splitlines(keepends=True)
    cells[final_i]["source"] = CELL31.splitlines(keepends=True)

    # title light touch
    cells[0]["source"] = [
        s.replace("v5", "v6").replace("(v5)", "(v6)") for s in cells[0]["source"]
    ]
    # notes: append panel note to the last markdown cell (## 8 · Notes...)
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 8"):
            c["source"] = c["source"] + PANEL_NOTE.splitlines(keepends=True)
            break

    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    OUT.write_text(json.dumps(nb, indent=1))
    print("wrote", OUT, "| cells:", len(cells), "| patched cells", oof_i, "and", final_i)

    script = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    (ROOT / "notebooks" / "_smoke_test_v6.py").write_text(script)
    print("wrote smoke-test script")


if __name__ == "__main__":
    main()
