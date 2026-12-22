"""Round 20 — three ports from the leader #1 evaluator, done honestly in OUR pipeline:

  1. Spearman rank-redundancy matrix of the 8 v8 members (do members decorrelate?).
  2. Shrunk Dirichlet blend-weight search, evaluated NESTED (weights selected on outer-train
     rows only, scored on held-out outer-val rows) — no in-sample selection bias. Two targets:
     full registry OOF and the trial-proxy slice.
  3. Broader shift-stress: re-run the protocol-sensitive members on a perturbed feature matrix
     (sparse MedDRA/ATC density drop, SAE/CTC reporting inflation, MH/CM deflation, schedule
     columns collapsed to their median) and measure blend degradation at seed 42.

Parts 1-2 use only saved 5-seed OOFs and are fast. Part 3 re-fits the 5 tuned design members +
bio + pair on shifted features (~13 min).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import models  # noqa: E402
from common import SEEDS, rank01  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from exp_v11_panel import build_panel  # noqa: E402
from exp_v18_bio import build_bio_features  # noqa: E402
from exp_v19_pair import pair_logit_predict  # noqa: E402

SEED = 42


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


def probit_rank(x):
    n = len(x)
    r = rankdata(np.asarray(x, float), method="average")
    return norm.ppf(np.clip((r - 0.5) / n, 1e-4, 1.0 - 1e-4))


# ---------------------------------------------------------------------------
# Load 8 members x 5-seed OOFs
# ---------------------------------------------------------------------------
def load_members():
    z = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")
    proxy = z["proxy"]
    names = ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet", "panel", "bio", "pair"]
    oof = {}
    for k in ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]:
        oof[k] = z[f"tuned_{k}"]                       # (5, n)
    oof["panel"] = np.load(ROOT / "reports" / "models" / "exp_v10_repeat.npz")["cold"]
    oof["bio"] = np.load(ROOT / "reports" / "models" / "exp_v18_repeat.npz")["bio"]
    oof["pair"] = np.load(ROOT / "reports" / "models" / "exp_v19_repeat.npz")["pair"]
    return names, oof, proxy


def shrunk_weight_search(M, t, e, shrink=0.35, n_grid=1500, seed=0):
    """Dirichlet simplex search on M (n x k) maximizing C-index, shrunk toward equal weights."""
    k = M.shape[1]
    rng = np.random.default_rng(seed)
    eq = np.ones(k) / k
    cand = np.vstack([rng.dirichlet(np.full(k, 0.5), n_grid // 2),
                      rng.dirichlet(np.full(k, 2.0), n_grid // 2)])
    best_w, best_c = eq, _c_index_one(M @ eq, t, e)
    for w in cand:
        c = _c_index_one(M @ w, t, e)
        if c > best_c:
            best_c, best_w = c, w
    shrunk = (1 - shrink) * best_w + shrink * eq
    shrunk /= shrunk.sum()
    return shrunk, _c_index_one(M @ shrunk, t, e), best_c


def nested_weight_cv(M, t, e, mask=None, shrink=0.35, n_grid=1500, seed=2026):
    """Honest nested estimate: weights fit on outer-train rows, scored on outer-val rows."""
    q = np.searchsorted(np.quantile(t, [0.25, 0.5, 0.75]), t, side="right")
    strata = e * 4 + q
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    k = M.shape[1]
    eq = np.ones(k) / k
    pred_eq = np.full(len(t), np.nan)
    pred_w = np.full(len(t), np.nan)
    weights = []
    for tr, va in rskf.split(np.zeros(len(t)), strata):
        tr_, va_ = (tr[mask[tr]], va[mask[va]]) if mask is not None else (tr, va)
        if len(tr_) < 60 or len(va_) < 20:
            continue
        w_sel, _, _ = shrunk_weight_search(M[tr_], t[tr_], e[tr_], shrink=shrink, n_grid=n_grid,
                                           seed=seed + len(weights))
        weights.append(w_sel)
        pred_eq[va_] = M[va_] @ eq
        pred_w[va_] = M[va_] @ w_sel
    ok = ~np.isnan(pred_w)
    c_eq = _c_index_one(pred_eq[ok], t[ok], e[ok])
    c_w = _c_index_one(pred_w[ok], t[ok], e[ok])
    return c_eq, c_w, np.mean(weights, axis=0)


# ---------------------------------------------------------------------------
# Shift stress
# ---------------------------------------------------------------------------
SPARSE_PFX = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")


def shift_stress(df, seed=0):
    """Protocol/recording perturbation simulating the trial-vs-registry recording shift."""
    rng = np.random.default_rng(seed)
    X = df.copy()
    for c in X.columns:
        cu = c.upper()
        base = cu[2:] if cu.startswith("C_") else cu
        if "QRSINTERV" in cu or "PRINTERV" in cu:
            X[c] = np.nan
        elif any(base.startswith(p) for p in SPARSE_PFX):
            nz = X[c].fillna(0) != 0
            X.loc[nz & (rng.random(len(X)) < 0.5), c] = 0.0
        elif base in ("SAECOUNT", "CTCCOUNT"):
            X[c] = X[c] * 2.0 + rng.poisson(0.5, size=len(X))
        elif base in ("MHCOUNT", "CMCOUNT"):
            X[c] = np.floor(X[c].fillna(0) * 0.5)
        elif c.startswith("n_") or c.endswith(("_visits", "_span", "_lastday")):
            X[c] = float(X[c].median()) if X[c].notna().any() else 0.0
    return X


def part1_spearman(names, oof):
    mean = {k: oof[k].mean(axis=0) for k in names}
    corr = pd.DataFrame(
        [[round(spearmanr(mean[a], mean[b]).statistic, 3) for b in names] for a in names],
        index=names, columns=names)
    print("\n=== 1. SPEARMAN RANK REDUNDANCY (mean 5-seed OOF) ===")
    print(corr.to_string())
    print("mean off-diagonal |rho|:", round(corr.values[np.triu_indices(8, 1)].mean(), 3))


def part2_weights(names, oof, t, e, proxy):
    M = np.column_stack([oof[k].mean(axis=0) for k in names])
    print("\n=== 2. NESTED SHRUNK WEIGHTS (honest: fit outer-train, score outer-val) ===")
    c_eq, c_w, w_full = nested_weight_cv(M, t, e, mask=None, shrink=0.35)
    print(f"FULL registry : equal {c_eq:.4f} -> nested-shrunk {c_w:.4f} (delta {c_w-c_eq:+.4f})")
    c_eq_p, c_w_p, w_proxy = nested_weight_cv(M, t, e, mask=proxy, shrink=0.40)
    print(f"TRIAL-PROXY   : equal {c_eq_p:.4f} -> nested-shrunk {c_w_p:.4f} (delta {c_w_p-c_eq_p:+.4f})")
    print("\nMean shrunk weights (full):")
    for n, w in sorted(zip(names, w_full), key=lambda kv: -kv[1]):
        print(f"  {n:8s}: {w:.4f}")
    print("Mean shrunk weights (proxy):")
    for n, w in sorted(zip(names, w_proxy), key=lambda kv: -kv[1]):
        print(f"  {n:8s}: {w:.4f}")


def part3_shift(names, oof, X, B, panel, t, e, folds):
    print("\n=== 3. SHIFT-STRESS (seed 42; protocol-sensitive members re-fit on perturbed features) ===")
    Xv = X.to_numpy(float)
    Bv = B.to_numpy(float)
    Pv = panel.to_numpy(float)

    # clean seed-42 OOFs (5 tuned from saved; bio/pair from saved; panel recomputed)
    z = np.load(ROOT / "reports" / "models" / "exp_v5_mlp_blend42.npz")
    clean = {k: z[k] for k in ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]}
    clean["bio"] = np.load(ROOT / "reports" / "models" / "exp_v18_bio.npz")["bio_cat"]
    clean["pair"] = np.load(ROOT / "reports" / "models" / "exp_v19_pair.npz")["pair"]
    clean["panel"] = np.zeros(len(t))
    for tr, va in folds:
        clean["panel"][va] = models.coxnet_fit(Pv[tr], t[tr], e[tr], Pv[va],
                                               l1_ratio=P("coxnet")["l1_ratio"],
                                               alpha_min_ratio=P("coxnet")["alpha_min_ratio"])

    Xs = shift_stress(X, SEED).to_numpy(float)     # design shifted
    Bs = shift_stress(B, SEED).to_numpy(float)     # bio shifted (recording totals)
    shift = {k: np.zeros(len(t)) for k in ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet", "bio", "pair"]}
    shift["panel"] = clean["panel"]                 # raw clinical -> invariant

    for tr, va in folds:
        px = P("xgb_cox"); shift["xgb_cox"][va] = models.xgb_cox(Xs[tr], t[tr], e[tr], Xs[va], rounds=px["rounds"], **{k: px[k] for k in ("max_depth", "subsample", "colsample_bytree", "min_child_weight", "reg_lambda")})
        pa = P("xgb_aft"); shift["xgb_aft"][va] = models.xgb_aft(Xs[tr], t[tr], e[tr], Xs[va], rounds=pa["rounds"], **{k: pa[k] for k in ("max_depth", "subsample", "colsample_bytree", "min_child_weight", "reg_lambda")})
        pc = P("cat_aft"); shift["cat_aft"][va] = models.cat_aft(Xs[tr], t[tr], e[tr], Xs[va], iters=pc["iters"], depth=pc["depth"], learning_rate=pc["learning_rate"], l2_leaf_reg=pc["l2_leaf_reg"])
        pr = P("rsf"); shift["rsf"][va] = models.rsf_fit(Xs[tr], t[tr], e[tr], Xs[va], n_estimators=pr["n_estimators"], min_samples_leaf=pr["min_samples_leaf"], max_features=pr["max_features"])
        pn = P("coxnet"); shift["coxnet"][va] = models.coxnet_fit(Xs[tr], t[tr], e[tr], Xs[va], l1_ratio=pn["l1_ratio"], alpha_min_ratio=pn["alpha_min_ratio"])
        shift["bio"][va] = models.cat_aft(Bs[tr], t[tr], e[tr], Bs[va], iters=pc["iters"], depth=pc["depth"], learning_rate=pc["learning_rate"], l2_leaf_reg=pc["l2_leaf_reg"])
        shift["pair"][va] = pair_logit_predict(Bs[tr], t[tr], e[tr], Bs[va])
        print(f"  fold done {time.time():.0f}s", flush=True)

    rk = lambda a: rankdata(a) / len(a)
    b_clean = np.mean([rk(clean[k]) for k in names], axis=0)
    b_shift = np.mean([rk(shift[k]) for k in names], axis=0)
    print(f"\n8-member rank blend: clean {_c_index_one(b_clean, t, e):.4f} -> shifted {_c_index_one(b_shift, t, e):.4f} (delta {_c_index_one(b_shift,t,e)-_c_index_one(b_clean,t,e):+.4f})")
    print("per-member clean -> shifted C:")
    for k in names:
        dc = _c_index_one(shift[k], t, e) - _c_index_one(clean[k], t, e)
        print(f"  {k:8s}: {_c_index_one(clean[k],t,e):.4f} -> {_c_index_one(shift[k],t,e):.4f} ({dc:+.4f})")


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    names, oof, proxy = load_members()

    part1_spearman(names, oof)
    part2_weights(names, oof, t, e, proxy)

    # shift stress needs the feature builders + folds
    train = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
    tabs = {tt: pd.read_csv(ROOT / "data" / "train" / f"{tt}.csv", low_memory=False)
            for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
    B = build_bio_features(train, tabs).reindex(X.index)
    panel = build_panel(X.index)[["grade", "ER", "PR", "menostat", "age"]]
    folds = make_folds(t, e, 5, SEED)
    part3_shift(names, oof, X, B, panel, t, e, folds)
    print(f"\ndone {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
