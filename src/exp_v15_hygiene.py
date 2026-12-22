"""Round 15 — variable hygiene: drop/collapse near-constant, severe-imbalance, and redundant columns.

Audit findings (raw train):
  * STAGEBSL vs META: Cramer V = 0.978 (near-perfect) — STAGEBSL is 97% Stage IV, META is 97%
    positive; STAGEBSL is redundant with META AND near-constant. STAGEINIT is NOT redundant
    (Cramer V 0.19) — only 34% were IV at diagnosis, so it carries the stage trajectory.
  * ETHNIC: 96.3% Caucasian, n=1 Black -> one-hot adds 6 near-noise columns.
  * Near-constant / severe imbalance: METALOC3 (99% absent), THERAPY4 (98.7% absent), THERAPY5
    (constant), RECSTATUS1 (85.5% neg), RECSTATUS3 (90.8% pos), THERAPY3 (94.7% absent).

Screen (seed 42, 6-model blend = 5 tuned + panel) on three drop-lists vs the full design. Gate:
keep a drop only if it improves full OOF without degrading the trial-proxy slice.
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


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


def match(cols, pred):
    return [c for c in cols if pred(c)]


VARIANTS = {
    "full":       [],
    "minimal":    [("STAGEBSL", lambda c: c.startswith("STAGEBSL"))],
    "moderate":   [("STAGEBSL", lambda c: c.startswith("STAGEBSL")),
                   ("ETHNIC",    lambda c: c.startswith("ETHNIC")),
                   ("METALOC3",  lambda c: c == "METALOC3"),
                   ("THERAPY4",  lambda c: c == "THERAPY4")],
    "aggressive": [("STAGEBSL", lambda c: c.startswith("STAGEBSL")),
                   ("ETHNIC",    lambda c: c.startswith("ETHNIC")),
                   ("METALOC3",  lambda c: c == "METALOC3"),
                   ("THERAPY4",  lambda c: c == "THERAPY4"),
                   ("RECSTATUS1", lambda c: c == "RECSTATUS1"),
                   ("RECSTATUS3", lambda c: c == "RECSTATUS3"),
                   ("THERAPY3",  lambda c: c == "THERAPY3")],
}

FIT = {
    "xgb_cox": lambda A, tt, ee, B: models.xgb_cox(A, tt, ee, B, **P("xgb_cox")),
    "xgb_aft": lambda A, tt, ee, B: models.xgb_aft(A, tt, ee, B, **P("xgb_aft")),
    "cat_aft": lambda A, tt, ee, B: models.cat_aft(A, tt, ee, B, **P("cat_aft")),
    "rsf": lambda A, tt, ee, B: models.rsf_fit(A, tt, ee, B, **P("rsf")),
    "coxnet": lambda A, tt, ee, B: models.coxnet_fit(A, tt, ee, B, **P("coxnet")),
}


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    proxy = trial_proxy_mask(X.index)
    folds = make_folds(t, e, 5, SEED)
    cols = list(X.columns)
    Xv = X.to_numpy(float)

    # panel (raw clinical core) is unaffected by design drops — compute once
    from exp_v11_panel import build_panel
    panel = build_panel(X.index)[["grade", "ER", "PR", "menostat", "age"]].to_numpy(float)
    panel_oof = np.zeros(len(t))
    for tr, va in folds:
        panel_oof[va] = models.coxnet_fit(panel[tr], t[tr], e[tr], panel[va],
                                          l1_ratio=P("coxnet")["l1_ratio"],
                                          alpha_min_ratio=P("coxnet")["alpha_min_ratio"])

    def run(Xm):
        oof = {k: np.zeros(len(t)) for k in FIT}
        for k, fn in FIT.items():
            for tr, va in folds:
                oof[k][va] = fn(Xm[tr], t[tr], e[tr], Xm[va])
        b = np.mean([rank01(v) for v in oof.values()] + [rank01(panel_oof)], axis=0)
        return (_c_index_one(b, t, e), _c_index_one(b[proxy], t[proxy], e[proxy]))

    print(f"{'variant':12s} {'drop':>4s} {'cols':>5s} {'full':>8s} {'proxy':>8s}")
    for name, rules in VARIANTS.items():
        drop = []
        for _, pred in rules:
            drop += match(cols, pred)
        keep = [i for i, c in enumerate(cols) if c not in set(drop)]
        Xm = Xv[:, keep]
        f, p = run(Xm)
        print(f"{name:12s} {len(drop):4d} {Xm.shape[1]:5d} {f:8.4f} {p:8.4f}  [{time.time()-t0:.0f}s]")

    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
