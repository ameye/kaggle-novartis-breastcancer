"""Round 14 — prior-therapy TRAJECTORY features (deeper longitudinal engineering).

Feature importance (round 12) put prior-therapy timing at the top: PM_first_start_day (#2),
PS_last_day (#5), PS_since_last (#6), PR_last_end_day (#7), PR_since_last_end (#8). The current
builder only extracts per-modality counts + basic timing. This adds the *trajectory* — the
cross-modality timeline, sequencing order, gaps, latest-line response dynamics, and total burden —
which is genuinely new signal.

All features are baseline-anchored (day 0 = baseline; negative days = before baseline) and use only
the prior-therapy tables -> leak-free. Screen: 6-model blend on design vs design+trajectory, seed 42.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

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


def trajectory_features(index, data_dir=None):
    """New prior-therapy trajectory features, indexed by USUBJID."""
    dd = Path(data_dir) if data_dir else ROOT / "data" / "train"
    med = pd.read_csv(dd / "PriorMED.csv", low_memory=False)
    rad = pd.read_csv(dd / "PriorRAD.csv", low_memory=False)
    sur = pd.read_csv(dd / "PriorSUR.csv", low_memory=False)
    idx = pd.Index(index)

    pm_s = med.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(idx)
    pm_e = med.groupby("USUBJID")["PTMEDENDDAY"].max().reindex(idx)
    pr_s = rad.groupby("USUBJID")["RADIOSTARTDAY"].min().reindex(idx)
    pr_e = rad.groupby("USUBJID")["RADIOENDDAY"].max().reindex(idx)
    ps_d = sur.groupby("USUBJID")["SURGERYDAY"].min().reindex(idx)

    starts = pd.concat([pm_s, pr_s, ps_d], axis=1)          # [PM, PR, PS] first days
    ends = pd.concat([pm_e, pr_e, ps_d], axis=1)            # [PM, PR, PS] last days
    out = {}
    # cross-modality timeline
    out["tx_first_day"] = starts.min(axis=1)                 # earliest treatment ever (<=0)
    out["tx_last_day"] = ends.max(axis=1)                    # latest treatment end/day
    out["tx_span"] = out["tx_last_day"] - out["tx_first_day"]   # total treatment-history length
    out["tx_since_last"] = -out["tx_last_day"]               # treatment-free interval to baseline
    out["tx_n_modalities"] = (~starts.isna()).sum(axis=1)    # how many of med/radio/surgery used

    # sequencing / gaps
    out["surg_first"] = (ps_d < starts[["PTMEDSTARTDAY", "RADIOSTARTDAY"]].min(axis=1)).astype(float)
    out["surg_to_med_gap"] = pm_s - ps_d                     # <0 => med before surgery
    out["med_to_radio_gap"] = pr_s - pm_s                    # <0 => radio before med

    # latest-line response trajectory (most recent regimen by end day, ongoing last)
    last = (med.sort_values("PTMEDENDDAY", na_position="last")
               .groupby("USUBJID").tail(1).set_index("USUBJID").reindex(idx))
    out["PM_last_bresp"] = last["PTMEDBRESP"].astype(float)          # best response of latest line
    out["PM_last_reas_prog"] = (last["PTMEDREAS"] == 1).astype(float)  # latest line stopped for progression
    out["PM_last_ongoing"] = last["PTMEDENDDAY"].isna().astype(float)  # latest line still active at baseline

    # treatment burden / duration
    med["dur"] = med["PTMEDENDDAY"] - med["PTMEDSTARTDAY"]
    out["PM_total_duration"] = med.groupby("USUBJID")["dur"].sum().reindex(idx)
    out["PM_n_ongoing"] = med[med["PTMEDENDDAY"].isna()].groupby("USUBJID").size().reindex(idx)
    rad["dur"] = rad["RADIOENDDAY"] - rad["RADIOSTARTDAY"]
    out["PR_first_start_day"] = pr_s
    out["PR_total_duration"] = rad.groupby("USUBJID")["dur"].sum().reindex(idx)

    return pd.DataFrame(out, index=index)


def cidx(v, t, e, proxy):
    return _c_index_one(v, t, e), _c_index_one(v[proxy], t[proxy], e[proxy])


def run_oof(Xv, t, e, folds):
    fitters = {
        "xgb_cox": lambda A, tt, ee, B: models.xgb_cox(A, tt, ee, B, **P("xgb_cox")),
        "xgb_aft": lambda A, tt, ee, B: models.xgb_aft(A, tt, ee, B, **P("xgb_aft")),
        "cat_aft": lambda A, tt, ee, B: models.cat_aft(A, tt, ee, B, **P("cat_aft")),
        "rsf": lambda A, tt, ee, B: models.rsf_fit(A, tt, ee, B, **P("rsf")),
        "coxnet": lambda A, tt, ee, B: models.coxnet_fit(A, tt, ee, B, **P("coxnet")),
    }
    oof = {k: np.zeros(len(t)) for k in fitters}
    for k, fn in fitters.items():
        for tr, va in folds:
            oof[k][va] = fn(Xv[tr], t[tr], e[tr], Xv[va])
    return oof


def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    proxy = trial_proxy_mask(X.index)
    folds = make_folds(t, e, 5, SEED)
    Xv = X.to_numpy(float)

    traj = trajectory_features(X.index)
    print(f"trajectory features {traj.shape}; non-null coverage:")
    print((~traj.isna()).sum().sort_values().head(5).to_string())

    Xa = np.hstack([Xv, traj.to_numpy(float)])
    print(f"design {Xv.shape} -> augmented {Xa.shape} (+{traj.shape[1]} trajectory cols)")

    from exp_v11_panel import build_panel
    panel = build_panel(X.index)[["grade", "ER", "PR", "menostat", "age"]].to_numpy(float)
    panel_oof = np.zeros(len(t))
    for tr, va in folds:
        panel_oof[va] = models.coxnet_fit(panel[tr], t[tr], e[tr], panel[va],
                                          l1_ratio=P("coxnet")["l1_ratio"],
                                          alpha_min_ratio=P("coxnet")["alpha_min_ratio"])

    oof_full = run_oof(Xv, t, e, folds)
    oof_aug = run_oof(Xa, t, e, folds)

    def blend(oof):
        b = np.mean([rank01(v) for v in oof.values()] + [rank01(panel_oof)], axis=0)
        return cidx(b, t, e, proxy)

    ff, fp = blend(oof_full)
    af, ap = blend(oof_aug)
    print(f"6-model blend BASE         full {ff:.4f} proxy {fp:.4f}")
    print(f"6-model blend +trajectory  full {af:.4f} proxy {ap:.4f}  (delta {af - ff:+.4f} / {ap - fp:+.4f})")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v14_traj.npz", proxy=proxy,
                        traj_names=np.array(traj.columns))
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
