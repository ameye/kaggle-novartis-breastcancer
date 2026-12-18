"""CV design mirroring the competition metric (domain-stratified Harrell's C).

Train contains only STUDYTYPE = 2, so within-train CV measures the observational stratum only.
Folds are stratified on (event, follow-up-time quartile) so every fold holds the same mix of
early/late events and censored patients.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from metrics import _c_index_one


def make_strata(time, event, n_time_bins: int = 4):
    bins = pd.qcut(pd.Series(time), n_time_bins, labels=False, duplicates="drop")
    return pd.Series(event).astype(int).astype(str) + "_" + bins.astype(str)


def make_folds(time, event, n_splits: int = 5, seed: int = 42):
    strata = make_strata(time, event)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(time)), strata))


def fold_scores(pred, time, event, folds):
    """Return (overall OOF C-index, list of per-fold C-indices)."""
    overall = _c_index_one(pred, time, event)
    per_fold = [_c_index_one(pred[va], time[va], event[va]) for _, va in folds]
    return overall, per_fold
