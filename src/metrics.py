"""Exact competition metric: Domain-Stratified Harrell's Concordance Index.

Concordance is computed separately inside each STUDYTYPE stratum and averaged 50/50.
Within a stratum, concordance follows
``lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)``:
higher prediction = higher risk = shorter expected PROGRESSDAY.

Pair rules:
- permissible if T_i < T_j and E_i == 1, or T_i == T_j and E_i == 1 and E_j == 0
- equal-time event pairs (T_i == T_j, E_i == E_j == 1) are excluded
- contribution 1.0 / 0.5 / 0.0 for (r_i > r_j) / (==) / (<)
"""
from __future__ import annotations

import numpy as np


def _c_index_one(pred, time, event):
    """Harrell's C for one stratum. pred: higher = higher risk."""
    pred = np.asarray(pred, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    order = np.argsort(time, kind="mergesort")
    t, e, r = time[order], event[order], pred[order]

    n = len(t)
    num = 0.0
    den = 0.0
    for i in range(n):
        if e[i] != 1:
            continue
        gt = np.nonzero(t > t[i])[0]
        if gt.size:
            den += gt.size
            num += float(np.sum(r[i] > r[gt])) + 0.5 * float(np.sum(r[i] == r[gt]))
        eq = np.nonzero((t == t[i]) & (e == 0))[0]
        if eq.size:
            den += eq.size
            num += float(np.sum(r[i] > r[eq])) + 0.5 * float(np.sum(r[i] == r[eq]))
    if den == 0:
        return float("nan")
    return num / den


def domain_stratified_c_index(pred, time, event, study_type):
    """Average of Harrell's C within each STUDY TYPE stratum (1 and 2)."""
    pred = np.asarray(pred, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    st = np.asarray(study_type)
    scores = {}
    for s in (1, 2):
        m = st == s
        if m.sum() == 0:
            continue
        scores[s] = _c_index_one(pred[m], time[m], event[m])
    vals = [v for v in scores.values() if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan"), scores
