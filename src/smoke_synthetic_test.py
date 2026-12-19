"""End-to-end smoke test with a synthetic 900-row hidden-like test set.

Creates a temp competition directory: 900 patients (40% STUDYTYPE=1, 60% STUDYTYPE=2) drawn from
the training data (test.csv without targets, test/ tables), with ECG QRS/PR NaN for STUDYTYPE=1
and the 60 train-zero columns activated for STUDYTYPE=1. Runs the v3 design + XGB-Cox/XGB-AFT
pipeline and checks submission format, finiteness, alignment and within-stratum variance.
"""
from __future__ import annotations

import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from design_v3 import build_design_v3  # noqa: E402
from exp_v3_models import xgb_aft, xgb_cox  # noqa: E402
from cv import make_folds  # noqa: E402

SRC = ROOT / "data"
TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]


def make_synthetic(n=900, frac_st1=0.40, seed=7):
    rng = np.random.default_rng(seed)
    out = Path(tempfile.mkdtemp(prefix="novartis_synth_test_"))
    tr = pd.read_csv(SRC / "train.csv", low_memory=False)
    ids = tr["USUBJID"].to_numpy()
    pick = rng.choice(ids, size=n, replace=False)
    t = tr.set_index("USUBJID").loc[pick].reset_index()
    st1 = np.zeros(n, dtype=bool)
    st1[rng.choice(n, size=int(frac_st1 * n), replace=False)] = True
    t.loc[st1, "STUDYTYPE"] = 1
    t.loc[~st1, "STUDYTYPE"] = 2

    zero_cols = [c for c in tr.columns if c not in ("USUBJID", "PROGRESS", "PROGRESSDAY")
                 and pd.to_numeric(tr[c], errors="coerce").fillna(0).abs().sum() == 0]
    for c in zero_cols:
        vals = rng.integers(0, 2, size=st1.sum()).astype(float)
        t.loc[st1, c] = vals

    test_df = t.drop(columns=["PROGRESS", "PROGRESSDAY"])
    out.mkdir(exist_ok=True)
    test_df.to_csv(out / "test.csv", index=False)
    (out / "test").mkdir(exist_ok=True)
    for tb in TABLES:
        d = pd.read_csv(SRC / "train" / f"{tb}.csv", low_memory=False)
        d = d[d["USUBJID"].isin(set(pick))].copy()
        if tb == "ECG":
            st1_ids = set(t.loc[st1, "USUBJID"])
            mask = d["USUBJID"].isin(st1_ids)
            d.loc[mask, ["QRSINTERV", "PRINTERV"]] = np.nan
        d.to_csv(out / "test" / f"{tb}.csv", index=False)
    ss = pd.DataFrame({"USUBJID": pick, "prediction": 0.0})
    ss.to_csv(out / "sample_submission.csv", index=False)
    # minimal train copy (the design builder needs train.csv + train/ even for test-only inference)
    tr.to_csv(out / "train.csv", index=False)
    (out / "train").mkdir(exist_ok=True)
    for tb in TABLES:
        pd.read_csv(SRC / "train" / f"{tb}.csv", low_memory=False).to_csv(out / "train" / f"{tb}.csv", index=False)
    return out, st1


def main():
    t0 = time.time()
    tmp, st1 = make_synthetic()
    print("synthetic test dir:", tmp, "| n=900 | STUDYTYPE=1:", int(st1.sum()), "| STUDYTYPE=2:", int((~st1).sum()))
    Xd, y, Xted, info = build_design_v3(tmp, use_clinical=True, use_physio=True, use_ordinal=True)
    print("design:", Xd.shape, "| test:", Xted.shape, "| cols:", info["n_cols"])
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = Xd.to_numpy(float)
    Xtv = Xted.to_numpy(float)

    # quick 5-fold OOF-free model fits per fold (same as notebook bagging with 1 seed)
    folds = make_folds(t, e, 5, 42)
    sco = np.mean([rankdata(xgb_cox(Xv[tr], t[tr], e[tr], Xtv)) / len(Xtv) for tr, va in folds], axis=0)
    saf = np.mean([rankdata(xgb_aft(Xv[tr], t[tr], e[tr], Xtv)) / len(Xtv) for tr, va in folds], axis=0)

    st = pd.read_csv(tmp / "test.csv")["USUBJID"].to_numpy()
    study = pd.read_csv(tmp / "test.csv").set_index("USUBJID").loc[Xted.index, "STUDYTYPE"].to_numpy()
    vals, counts = np.unique(study, return_counts=True)
    print("stratum sizes:", dict(zip(vals.tolist(), counts.tolist())))
    assert len(vals) > 1 and counts.min() >= 20

    pred = np.zeros(len(study))
    for s in vals:
        m = study == s
        pred[m] = 0.5 * (rankdata(sco[m]) / m.sum()) + 0.5 * (rankdata(saf[m]) / m.sum())

    sub = pd.DataFrame({"USUBJID": Xted.index.to_numpy(), "prediction": pred})
    ss = pd.read_csv(tmp / "sample_submission.csv")
    sub = ss[["USUBJID"]].merge(sub, on="USUBJID", how="left")
    assert len(sub) == 900 and sub["USUBJID"].is_unique
    assert sub["prediction"].notna().all() and np.isfinite(sub["prediction"]).all()
    for s in vals:
        m = study == s
        assert pred[m].std() > 0, f"degenerate predictions inside stratum {s}"
    print(f"PASS: rows={len(sub)}, finite, aligned, variance within both strata "
          f"(sd st1={pred[study==1].std():.3f}, st2={pred[study==2].std():.3f}) | runtime {time.time()-t0:.1f}s")
    sub.to_csv(tmp / "submission_synthetic.csv", index=False)
    print("submission written to", tmp / "submission_synthetic.csv")


if __name__ == "__main__":
    main()
