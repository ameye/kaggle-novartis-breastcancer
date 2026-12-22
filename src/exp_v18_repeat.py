"""Round 18 repeat — 5-seed confirmation of the bio-feature CatBoost-AFT member.

Seed-42: bio cat-aft adds +0.0016 full / +0.0031 proxy to the 6-model blend. Confirm across 5 seeds
(reuse saved tuned 5-seed OOFs + panel; only the bio cat-aft OOF is re-fit).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import models  # noqa: E402
from common import SEEDS, rank01  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from exp_v11_panel import build_panel  # noqa: E402
from exp_v18_bio import build_bio_features  # noqa: E402


def P(m):
    return json.load(open(ROOT / "reports" / "models" / f"tune_{m}.json"))["best_params"]


def main():
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    z = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")
    proxy = z["proxy"]
    base = [f"tuned_{k}" for k in ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]]
    panel = np.load(ROOT / "reports" / "models" / "exp_v10_repeat.npz")["cold"]

    train = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
    tabs = {tt: pd.read_csv(ROOT / "data" / "train" / f"{tt}.csv", low_memory=False)
            for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
    B = build_bio_features(train, tabs).reindex(X.index).to_numpy(float)

    bio = np.zeros((len(SEEDS), len(t)))
    for si, seed in enumerate(SEEDS):
        for tr, va in make_folds(t, e, 5, seed):
            bio[si, va] = models.cat_aft(B[tr], t[tr], e[tr], B[va], **P("cat_aft"))
        print(f"seed {seed} done", flush=True)

    fb, pb, fa, pa = [], [], [], []
    for s in range(len(SEEDS)):
        oof6 = [z[k][s] for k in base] + [panel[s]]
        b6 = np.mean([rank01(v) for v in oof6], axis=0)
        b7 = np.mean([rank01(v) for v in oof6] + [rank01(bio[s])], axis=0)
        fb.append(_c_index_one(b6, t, e)); pb.append(_c_index_one(b6[proxy], t[proxy], e[proxy]))
        fa.append(_c_index_one(b7, t, e)); pa.append(_c_index_one(b7[proxy], t[proxy], e[proxy]))
    fb, pb, fa, pa = map(np.array, [fb, pb, fa, pa])
    print(f"6-model        full {fb.mean():.4f}±{fb.std():.4f}  proxy {pb.mean():.4f}±{pb.std():.4f}")
    print(f"7-model +bio   full {fa.mean():.4f}±{fa.std():.4f}  proxy {pa.mean():.4f}±{pa.std():.4f}")
    print(f"paired delta   full {(fa-fb).mean():+.4f}  proxy {(pa-pb).mean():+.4f}")
    for s, seed in enumerate(SEEDS):
        print(f"  seed {seed}: full {fa[s]-fb[s]:+.4f}  proxy {pa[s]-pb[s]:+.4f}")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v18_repeat.npz", bio=bio, proxy=proxy)


if __name__ == "__main__":
    main()
