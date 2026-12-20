"""Round 9 — trial-shift simulation (port of the 0.71 notebook's shift proxy).

The top public notebook ships a *separate* model for the STUDYTYPE=1 (trial) side and validates
it against a synthetic shift: "schedule counts -> constant, recording counts -> Poisson-inflated".
Our train is 100% observational (STUDYTYPE=2), so we cannot score the real trial slice; this
script simulates the observational->trial shift on our design matrix and answers two questions:

  A. ROBUSTNESS   — if the hidden trial patients' follow-up features are protocol-fixed
                    (constant schedule span) and more completely recorded (Poisson-inflated
                    counts), how much of our 5-model blend's C survives on the trial-proxy slice?
  B. AUGMENTATION — does training on a mix of original + trial-shifted rows make the blend
                    *more* robust (better proxy C) without hurting full C?

Shift semantics (applied only to follow-up STRUCTURE features, never to clinical values):
  schedule -> constant : *_lastday / *_since_last / ECOG_lastday / QS_lastday set to their column
                         median; has_* coverage flags -> 1; n_missing_row -> 0.
  recording -> Poisson : *_n measurement counts (VS_/ECG_/QS1_/QS2_/ECOG_/QS_ prefixes) redrawn
                         from Poisson(mean * INFLATE). Value columns keep their NaN structure
                         (we cannot fabricate the underlying vital-sign / QoL measurements).

Offline-safe (numpy only). Seed-42 screen; repeat on the 5 seeds if augmentation is promising.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import models  # noqa: E402
from common import rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

SEED = 42
INFLATE = 1.5
COUNT_PREFIXES = ("VS_", "ECG_", "QS1_", "QS2_", "ECOG_", "QS_")
SPAN_SUFFIXES = ("_lastday", "_since_last")


def schedule_cols(X):
    return [c for c in X.columns
            if c == "n_missing_row" or c.startswith("has_")
            or c.endswith(SPAN_SUFFIXES) or c in ("ECOG_lastday", "QS_lastday")]


def recording_cols(X):
    return [c for c in X.columns if c.endswith("_n") and c.startswith(COUNT_PREFIXES)]


def trial_shift(X: np.ndarray, col_names, sched_names, rec_names, rng: np.random.Generator, inflate: float = INFLATE):
    """Return a trial-shifted copy of the design matrix (same column order)."""
    Xs = X.copy()
    for j, c in enumerate(col_names):
        if c in sched_names:
            if c == "n_missing_row":
                Xs[:, j] = 0.0
            elif c.startswith("has_"):
                Xs[:, j] = 1.0
            else:  # *_lastday / *_since_last -> protocol-fixed follow-up span
                Xs[:, j] = np.nanmedian(X[:, j])
        elif c in rec_names:
            lam = np.nanmean(X[:, j]) * inflate + 1e-6
            Xs[:, j] = rng.poisson(lam, size=X.shape[0]).astype(float)
    return Xs


def c_index_all(v, t, e, proxy):
    return _c_index_one(v, t, e), _c_index_one(v[proxy], t[proxy], e[proxy])


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)
    proxy = trial_proxy_mask(X.index)
    folds = make_folds(t, e, 5, SEED)
    col_names = list(X.columns)
    sched_names = set(schedule_cols(X))
    rec_names = set(recording_cols(X))
    print(f"shift targets: {len(sched_names)} schedule-span cols, {len(rec_names)} recording-count cols")

    def P(m):
        return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]

    fitters = {
        "xgb_cox": lambda A, tt, ee, B: models.xgb_cox(A, tt, ee, B, **P("xgb_cox")),
        "xgb_aft": lambda A, tt, ee, B: models.xgb_aft(A, tt, ee, B, **P("xgb_aft")),
        "cat_aft": lambda A, tt, ee, B: models.cat_aft(A, tt, ee, B, **P("cat_aft")),
        "rsf": lambda A, tt, ee, B: models.rsf_fit(A, tt, ee, B, **P("rsf")),
        "coxnet": lambda A, tt, ee, B: models.coxnet_fit(A, tt, ee, B, **P("coxnet")),
    }
    base = list(fitters)

    # ---- baseline: load the seed-42 tuned OOFs saved in round 5
    z = np.load(ROOT / "reports" / "models" / "exp_v5_mlp_blend42.npz")
    oof = {k: z[k] for k in base}
    b5 = np.mean([rank01(oof[k]) for k in base], axis=0)
    fb, pb = c_index_all(b5, t, e, proxy)
    print(f"baseline blend    full {fb:.4f} proxy {pb:.4f}")

    # ---- A. robustness: evaluate each model on a trial-shifted validation split
    rng = np.random.default_rng(SEED)
    shifted = {k: np.zeros(len(t)) for k in base}
    for k, fn in fitters.items():
        for tr, va in folds:
            shifted[k][va] = fn(Xv[tr], t[tr], e[tr], trial_shift(Xv[va], col_names, sched_names, rec_names, rng))
    bs = np.mean([rank01(shifted[k]) for k in base], axis=0)
    fs, ps = c_index_all(bs, t, e, proxy)
    print(f"shifted-EVAL      full {fs:.4f} proxy {ps:.4f}  (delta {fs - fb:+.4f} / {ps - pb:+.4f})")

    # ---- B. augmentation: train on original + shifted rows, evaluate on original
    aug = {k: np.zeros(len(t)) for k in base}
    for k, fn in fitters.items():
        for tr, va in folds:
            Xtr_aug = np.vstack([Xv[tr], trial_shift(Xv[tr], col_names, sched_names, rec_names, rng)])
            t_aug = np.concatenate([t[tr], t[tr]])
            e_aug = np.concatenate([e[tr], e[tr]])
            aug[k][va] = fn(Xtr_aug, t_aug, e_aug, Xv[va])
    ba = np.mean([rank01(aug[k]) for k in base], axis=0)
    fa, pa = c_index_all(ba, t, e, proxy)
    print(f"shift-AUG train   full {fa:.4f} proxy {pa:.4f}  (delta {fa - fb:+.4f} / {pa - pb:+.4f})")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v9_shift.npz",
                        shifted_eval=bs, shift_aug=ba, proxy=proxy)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
