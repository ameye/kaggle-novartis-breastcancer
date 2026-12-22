"""Round 16 — probit-rank (Gaussian) blending vs plain rank-average.

The leaderboard #1 code blends members on norm.ppf(rank) instead of raw ranks, which spreads the
tails and weights extreme ranks more. Screen this against our current rank01 blend on the saved
5-seed tuned OOFs + panel (6 members), no refitting needed.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import SEEDS, rank01  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402


def probit_rank(x):
    n = len(x)
    r = rankdata(np.asarray(x, float), method="average")
    u = np.clip((r - 0.5) / n, 1e-4, 1.0 - 1e-4)
    return norm.ppf(u)


def main():
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    z = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")
    proxy = z["proxy"]
    base = ["tuned_xgb_cox", "tuned_xgb_aft", "tuned_cat_aft", "tuned_rsf", "tuned_coxnet"]
    panel = np.load(ROOT / "reports" / "models" / "exp_v10_repeat.npz")["cold"]  # P5 coxnet, 5 seeds

    print(f"{'seed':>6} {'rank_full':>10} {'probit_full':>11} {'d_full':>8} {'rank_proxy':>11} {'probit_proxy':>12} {'d_proxy':>8}")
    rf, pf, rp, pp = [], [], [], []
    for s, seed in enumerate(SEEDS):
        oof = [z[k][s] for k in base] + [panel[s]]
        b_rank = np.mean([rank01(v) for v in oof], axis=0)
        b_prob = np.mean([probit_rank(v) for v in oof], axis=0)
        f_rank = _c_index_one(b_rank, t, e)
        f_prob = _c_index_one(b_prob, t, e)
        p_rank = _c_index_one(b_rank[proxy], t[proxy], e[proxy])
        p_prob = _c_index_one(b_prob[proxy], t[proxy], e[proxy])
        rf.append(f_rank); pf.append(f_prob); rp.append(p_rank); pp.append(p_prob)
        print(f"{seed:>6} {f_rank:10.4f} {f_prob:11.4f} {f_prob-f_rank:+8.4f} "
              f"{p_rank:11.4f} {p_prob:12.4f} {p_prob-p_rank:+8.4f}")
    print(f"\nrank01  blend: full {np.mean(rf):.4f}±{np.std(rf):.4f}  proxy {np.mean(rp):.4f}±{np.std(rp):.4f}")
    print(f"probit  blend: full {np.mean(pf):.4f}±{np.std(pf):.4f}  proxy {np.mean(pp):.4f}±{np.std(pp):.4f}")
    print(f"paired delta:   full {np.mean(np.array(pf)-np.array(rf)):+.4f}  proxy {np.mean(np.array(pp)-np.array(rp)):+.4f}")


if __name__ == "__main__":
    main()
