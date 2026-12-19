"""Shared paths, seeds, scoring and blending helpers for the experiment scripts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from cv import make_folds
from metrics import _c_index_one

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "models"
SEED = 42
SEEDS = [42, 7, 2025, 101, 314]


def rank01(a):
    """Rank-normalise to (0, 1]."""
    return rankdata(a) / len(a)


def zscore(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def trial_proxy_mask(index, data_dir=None):
    """Boolean mask for the trial-like slice: META == 1, baseline ECOG <= 1, complete receptor records."""
    data_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    train = pd.read_csv(data_dir / "train.csv", low_memory=False).set_index("USUBJID").loc[index]
    ecog = pd.read_csv(data_dir / "train" / "ECOG.csv").sort_values(["USUBJID", "ECOGDAY"])
    ecog_first = ecog.groupby("USUBJID")["ECOG"].first().reindex(index)
    receptors = train[["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]]
    return (train["META"].eq(1) & ecog_first.le(1) & receptors.notna().all(axis=1)).to_numpy()


def oof_predictions(fit_predict, X, t, e, folds):
    """Out-of-fold predictions; ``fit_predict(X_tr, t_tr, e_tr, X_va)`` returns validation scores."""
    oof = np.zeros(len(t))
    for tr, va in folds:
        oof[va] = fit_predict(X[tr], t[tr], e[tr], X[va])
    return oof


def repeated_oof(fit_predict, X, t, e, seeds=SEEDS, n_splits=5):
    """Per-seed OOF predictions, shape (n_seeds, n)."""
    return np.array([oof_predictions(fit_predict, X, t, e, make_folds(t, e, n_splits, seed))
                     for seed in seeds])


def seed_scores(per_seed, t, e, proxy=None):
    """Harrell's C per seed on all rows, and on the ``proxy`` slice when given."""
    full = [_c_index_one(v, t, e) for v in per_seed]
    if proxy is None:
        return full, None
    return full, [_c_index_one(v[proxy], t[proxy], e[proxy]) for v in per_seed]


def blend_per_seed(store, models, kind="rank"):
    """Blend per-seed OOFs. ``models`` is a list of names (equal weights) or a {name: weight} dict."""
    transform = rank01 if kind == "rank" else zscore
    n_seeds = len(next(iter(store.values())))
    blended = []
    for s in range(n_seeds):
        if isinstance(models, dict):
            blended.append(np.sum([transform(store[k][s]) * w for k, w in models.items()], axis=0))
        else:
            blended.append(np.mean([transform(store[k][s]) for k in models], axis=0))
    return np.array(blended)
