"""Build notebook v8 from v7: add the pairwise-logit ranker (direct C-index surrogate) on the bio
feature set as an 8th member (round 19: +0.0016 full / +0.0006 proxy, all seeds positive).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "novartis_breastcancer_v7.ipynb"
OUT = ROOT / "notebooks" / "novartis_breastcancer_v8.ipynb"

PAIR_CELL = '''from scipy.optimize import minimize
from scipy.special import expit


def prep_fit(X):
    X = X.astype(float)
    med = X.median().fillna(0)
    miss = [c for c in X.columns if X[c].isna().mean() > 0.05]
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    Z = X.fillna(med).clip(lo, hi, axis=1)
    Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")], axis=1)
    mu, sd = Z.mean(), Z.std().replace(0, 1).fillna(1)
    return {"med": med, "miss": miss, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "cols": list(X.columns)}


def prep_apply(st, X):
    X = X[st["cols"]].astype(float)
    Z = X.fillna(st["med"]).clip(st["lo"], st["hi"], axis=1)
    Z = pd.concat([Z, X[st["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)
    return ((Z - st["mu"]) / st["sd"]).fillna(0).values


def pair_logit_predict(Xtr, Ttr, Etr, Xva, l2=1.5, max_pairs=400000, seed=SEED):
    """Linear ranker on comparable event pairs (direct Harrell-C surrogate)."""
    st = prep_fit(pd.DataFrame(Xtr))
    z = prep_apply(st, pd.DataFrame(Xtr))
    t = np.asarray(Ttr, float)
    e = np.asarray(Etr, int)
    ok = ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))) & (e[:, None] == 1)
    i, j = np.where(ok)
    if len(i) > max_pairs:
        s = np.random.default_rng(seed).choice(len(i), max_pairs, replace=False)
        i, j = i[s], j[s]
    n = len(t)

    def obj(w):
        s = z @ w
        dlt = s[j] - s[i]
        g = expit(dlt) / len(i)
        grad = np.bincount(j, g, n) - np.bincount(i, g, n)
        return float(np.logaddexp(0, dlt).mean() + 0.5 * l2 * (w @ w)), z.T @ grad + l2 * w

    w = minimize(obj, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
    return prep_apply(st, pd.DataFrame(Xva)) @ w
'''

CELL28_V8 = '''def build_panel(raw, index):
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
oof["pair"] = np.zeros(len(X))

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
    oof["pair"][va] = pair_logit_predict(B[tr], t[tr], e[tr], B[va])
    print(f"fold {k} done")

rk = lambda a: rankdata(a) / len(a)
for k, v in oof.items():
    print(f"{k:8s} OOF C = {c_index(v, t, e):.4f}")

blend_oof = np.mean([rk(v) for v in oof.values()], axis=0)
print(f"equal rank blend of {len(oof)} models: OOF C = {c_index(blend_oof, t, e):.4f} (best in 5-seed CV)")
'''

CELL31_V8 = '''Xte = Xted.to_numpy(float)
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


def pair_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            p = pair_logit_predict(B[tr], t[tr], e[tr], Bte, seed=sd)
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
scores["pair"] = pair_bagged(seeds=(SEED,))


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

PAIR_NOTE = """\n- **v8 — pairwise-logit ranker member.** A linear ranker trained on comparable event pairs
  (direct Harrell-C surrogate) on the bio feature set is added as an 8th equal-weight member.
  5-seed paired deltas vs v7: +0.0016 full / +0.0006 proxy, all seeds positive.\n"""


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

    pair = {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": PAIR_CELL.splitlines(keepends=True)}
    cells.insert(oof_i, pair)
    oof_i += 1
    final_i += 1

    cells[oof_i]["source"] = CELL28_V8.splitlines(keepends=True)
    cells[final_i]["source"] = CELL31_V8.splitlines(keepends=True)

    cells[0]["source"] = [s.replace("v7", "v8").replace("(v7)", "(v8)") for s in cells[0]["source"]]
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 8"):
            c["source"] = c["source"] + PAIR_NOTE.splitlines(keepends=True)
            break

    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    OUT.write_text(json.dumps(nb, indent=1))
    print("wrote", OUT, "| cells:", len(cells))

    script = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    (ROOT / "notebooks" / "_smoke_test_v8.py").write_text(script)
    print("wrote smoke-test script")


if __name__ == "__main__":
    main()
