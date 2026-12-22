"""Round 19 — pairwise logistic ranker (direct C-index surrogate) on the bio feature set.

Leaderboard #1 (pub_models.PairLogit) trains a linear model on comparable event pairs with a
logistic loss — a direct surrogate for Harrell's C, unlike our Cox/AFT likelihoods. Round 8's pair
ranker on the full design was weak (0.618); here we use the leader's exact preprocessing (median
impute + missing flags + 1/99% clip + z-score) on the DIVERSE bio feature set, and screen it as an
8th blend member (seed 42 first).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import models  # noqa: E402
from common import rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from exp_v18_bio import build_bio_features  # noqa: E402

SEED = 42


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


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


def pair_logit_predict(Xtr, Ttr, Etr, Xva, l2=1.5, max_pairs=400000):
    st = prep_fit(pd.DataFrame(Xtr))
    z = prep_apply(st, pd.DataFrame(Xtr))
    t = np.asarray(Ttr, float)
    e = np.asarray(Etr, int)
    ok = ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))) & (e[:, None] == 1)
    i, j = np.where(ok)
    rng = np.random.default_rng(SEED)
    if len(i) > max_pairs:
        s = rng.choice(len(i), max_pairs, replace=False)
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
    B = build_bio_features(train, tabs).reindex(X.index).to_numpy(float)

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

    bio_cat = np.load(ROOT / "reports" / "models" / "exp_v18_bio.npz")["bio_cat"]  # seed-42 bio cat OOF

    pair = np.zeros(len(t))
    for tr, va in folds:
        pair[va] = pair_logit_predict(B[tr], t[tr], e[tr], B[va])
        print(f"fold done {time.time()-t0:.0f}s", flush=True)
    c_p = _c_index_one(pair, t, e)
    print(f"bio pair-logit standalone full {c_p:.4f} proxy {_c_index_one(pair[proxy], t[proxy], e[proxy]):.4f} [{time.time()-t0:.0f}s]")

    def blend(members):
        b = np.mean([rank01(v) for v in members], axis=0)
        return _c_index_one(b, t, e), _c_index_one(b[proxy], t[proxy], e[proxy])

    base7 = [oof5[k] for k in base] + [panel_oof, bio_cat]
    f7, p7 = blend(base7)
    f8, p8 = blend(base7 + [pair])
    print(f"7-model (v7)    full {f7:.4f} proxy {p7:.4f}")
    print(f"8-model (+pair) full {f8:.4f} proxy {p8:.4f}  (delta {f8-f7:+.4f} / {p8-p7:+.4f})")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v19_pair.npz", pair=pair, proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
