"""Round 8 — port three distribution-shift techniques from the top public 0.71 notebook
(areebbb "What survives a change of study?").

All scipy/sklearn/numpy only, so they run offline on the Kaggle image with no extra wheels.

1. comparable-pair linear ranker (weighted graph-Laplacian closed form)
2. martingale-residual ExtraTrees
3. censored horizon ensembles (HistGradientBoostingClassifier + inverse censoring weights)

Seed-42 screen first; 5x5 if any member beats the current 5-model blend.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import ndtri
from scipy.sparse import coo_matrix

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402

from common import rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

SEED = 42
X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
t = y["PROGRESSDAY"].to_numpy(float)
e = y["PROGRESS"].to_numpy(int)
Xv = X.to_numpy(float)
proxy = trial_proxy_mask(X.index)


# ----------------------------------------------------------------------------
def _pairs(t, e):
    """Ordered comparable pairs: (i event) vs (j later, or same-time censored)."""
    t = np.asarray(t); e = np.asarray(e).astype(bool)
    return np.where(e[:, None] & ((t[:, None] < t) | ((t[:, None] == t) & ~e)))


class _Scale:
    """Median-fill, normal-score transform continuous cols (>8 unique), z-score, clip +-3.5.

    The normal-score (probit of empirical rank) transform is applied within-train only;
    validation rows are mapped through the train rank distribution (leak-safe).
    """
    def __init__(self, Z):
        self.med = np.nanmedian(Z, axis=0)
        self.cont = {}   # col index -> sorted train values (empirical CDF)
        out = np.zeros_like(Z)
        Zf = np.where(np.isnan(Z), self.med, Z)
        for j in range(Zf.shape[1]):
            col = Zf[:, j]
            if np.unique(col).size > 8:
                a = np.sort(col)
                self.cont[j] = a
                out[:, j] = ndtri((np.searchsorted(a, col, "left")
                                   + np.searchsorted(a, col, "right") + 1) / (2 * len(a) + 2))
            else:
                out[:, j] = col
        self.mu = out.mean(0)
        self.sd = out.std(0).clip(0.12)

    def apply(self, Z):
        Zf = np.where(np.isnan(Z), self.med, Z)
        out = np.zeros_like(Zf)
        for j in range(Zf.shape[1]):
            col = Zf[:, j]
            if j in self.cont:
                a = self.cont[j]
                out[:, j] = ndtri((np.searchsorted(a, col, "left")
                                   + np.searchsorted(a, col, "right") + 1) / (2 * len(a) + 2))
            else:
                out[:, j] = col
        return ((out - self.mu) / self.sd).clip(-3.5, 3.5)


def pair_fit(Xtr, ttr, etr, pen=1.0):
    sc = _Scale(Xtr)
    Z = sc.apply(Xtr)
    i, j = _pairs(ttr, etr)
    n = len(ttr)
    deg = np.bincount(np.r_[i, j], minlength=n)
    w = 1 / np.sqrt(deg[i] * deg[j])
    w = w / w.sum()
    edge = coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    rhs = np.bincount(i, w, minlength=n) - np.bincount(j, w, minlength=n)
    total = edge + edge.T
    d = np.asarray(total.sum(axis=1)).ravel()
    gram = Z.T @ (d[:, None] * Z - total @ Z)
    coef = solve(gram + pen * np.eye(Z.shape[1]), Z.T @ rhs, assume_a="pos")
    return coef, sc


def pair_predict(Xtr, ttr, etr, Xva):
    coef, sc = pair_fit(Xtr, ttr, etr)
    return sc.apply(Xva) @ coef


def _martingale_target(t, e):
    t = np.asarray(t, float); e = np.asarray(e, float)
    ut = np.unique(t)
    d = np.array([e[t == u].sum() for u in ut])
    nrisk = np.array([(t >= u).sum() for u in ut])
    H = np.cumsum(d / nrisk)
    return e - H[np.searchsorted(ut, t)]


def et_mart_predict(Xtr, ttr, etr, Xva, n=500, leaf=20, mf=0.3):
    imp = SimpleImputer(strategy="median").fit(Xtr)
    m = ExtraTreesRegressor(n_estimators=n, min_samples_leaf=leaf, max_features=mf,
                            n_jobs=-1, random_state=SEED)
    m.fit(imp.transform(Xtr), _martingale_target(ttr, etr))
    return m.predict(imp.transform(Xva))


def horizon_predict(Xtr, ttr, etr, Xva, cuts=(182, 274, 365, 548, 730, 912, 1095)):
    """Censored binary classifiers at each horizon with inverse-censoring weights; averaged."""
    times, ix, counts = np.unique(ttr, return_inverse=True, return_counts=True)
    cens = np.bincount(ix, weights=(etr == 0))
    surv = np.r_[1.0, np.cumprod(1.0 - cens / np.cumsum(counts[::-1])[::-1])]
    Xt = np.asarray(Xtr, float)
    models, transforms = [], []
    imp = SimpleImputer(strategy="median").fit(Xt)
    Xti = imp.transform(Xt)
    for cut in cuts:
        keep = (ttr >= cut) | (etr == 1)
        ybin = ((ttr < cut) & (etr == 1)).astype(int)
        loc = np.searchsorted(times, np.minimum(ttr[keep], cut))
        wts = 1 / np.maximum(0.2, surv[loc])
        m = HistGradientBoostingClassifier(max_iter=95, min_samples_leaf=35, max_leaf_nodes=4,
                                           learning_rate=0.04, l2_regularization=12.0,
                                           random_state=54, early_stopping=False)
        m.fit(Xti[keep], ybin[keep], sample_weight=wts)
        models.append(m)
    Xva_i = imp.transform(np.asarray(Xva, float))
    return np.mean([m.predict_proba(Xva_i)[:, 1] for m in models], axis=0)


# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    folds = make_folds(t, e, 5, SEED)
    oof = {}
    for name, fn in [("pair", pair_predict), ("et_mart", et_mart_predict), ("horizon", horizon_predict)]:
        o = np.zeros(len(t))
        for tr, va in folds:
            o[va] = fn(Xv[tr], t[tr], e[tr], Xv[va])
        oof[name] = o
        print(f"{name:9s} full {_c_index_one(o, t, e):.4f} proxy {_c_index_one(o[proxy], t[proxy], e[proxy]):.4f} "
              f"[{time.time()-t0:5.1f}s]", flush=True)

    # blend with the tuned 5-model seed-42 OOFs saved in round 5
    z = np.load(ROOT / "reports" / "models" / "exp_v5_mlp_blend42.npz")
    base = ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]
    for k in base:
        oof[k] = z[k]

    def c_idx(v):
        return _c_index_one(v, t, e)

    b5 = np.mean([rank01(oof[k]) for k in base], axis=0)
    print(f"\n5-model blend      full {c_idx(b5):.4f} proxy {_c_index_one(b5[proxy], t[proxy], e[proxy]):.4f}")
    for name in ["pair", "et_mart", "horizon"]:
        for combo in [[name], ["pair", name], ["pair", "et_mart", "horizon"]]:
            if name not in combo:
                continue
            names = base + combo
            bl = np.mean([rank01(oof[k]) for k in names], axis=0)
            print(f"blend+{'+'.join(combo):26s} full {c_idx(bl):.4f} proxy {_c_index_one(bl[proxy], t[proxy], e[proxy]):.4f}")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v8_seed42.npz",
                        pair=oof["pair"], et_mart=oof["et_mart"], horizon=oof["horizon"], proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
