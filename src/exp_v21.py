"""Round 21 — port the leader's Compact_IPCW_P head and test it honestly on OUR folds.

Compact_IPCW_P (leader's `our_heads`) = mean-probit of three members on a ~50-feature compact
clinical set (K2/CLIN + MEAS): IPCW CatBoost horizon classifiers (7 horizons x 3 seeds) on CLIN,
same on CLIN_MEAS, and a PairLogit on CLIN. It scored 0.6521 full / 0.6395 proxy in the V14 1x5
run — the leader's single strongest component. Test it on our 5-seed folds and compare to the v8
8-member blend (honest, same folds, saved OOFs).
"""
from __future__ import annotations

import ast
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import SEEDS, rank01  # noqa: E402  (our common)
from cv import make_folds  # noqa: E402
from metrics import _c_index_one  # noqa: E402

# Extract the leader V14's embedded modules (features/k1/pub_models/our_heads) into a temp dir.
V14 = ROOT / "references" / "leader_v14" / "novartis_bc_v14_patched.py"
tree = ast.parse(V14.read_text())
mods = None
for node in tree.body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == "EMBEDDED_MODULES":
                mods = ast.literal_eval(node.value)
assert mods, "EMBEDDED_MODULES not found"
mod_dir = Path(tempfile.mkdtemp(prefix="v14_mods_"))
for fn, txt in mods.items():
    (mod_dir / fn).write_text(txt)
sys.path.insert(0, str(mod_dir))

import our_heads as oh  # noqa: E402  (leader's compact heads)


def probit_rank(x):
    a = np.asarray(x, float)
    n = len(a)
    if n <= 4:
        return rank01(a) - 0.5
    r = rankdata(a, method="average")
    return norm.ppf(np.clip((r - 0.5) / n, 1e-4, 1.0 - 1e-4))


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"USUBJID": "string"})
    tabs = {tt: pd.read_csv(ROOT / "data" / "train" / f"{tt}.csv", dtype={"USUBJID": "string"})
            for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
    t = train["PROGRESSDAY"].to_numpy(float)
    e = train["PROGRESS"].to_numpy(int)
    T_res = np.maximum(t - 99.0, 1.0)
    proxy = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")["proxy"]

    F = oh.build_features(train, tabs).reset_index(drop=True)
    keep = oh.usable(F)
    F = F[keep]
    print(f"compact-clinical features: {F.shape}")

    members = oh.our_members()

    # 5-seed OOF for Compact_IPCW_P
    oof = np.zeros((len(SEEDS), len(train)), float)
    for si, seed in enumerate(SEEDS):
        for tr, va in make_folds(t, e, 5, seed):
            for m in members.values():
                m.fit(F.iloc[tr], T_res[tr], e[tr])
            oof[si, va] = probit_rank(np.mean([probit_rank(m.predict(F.iloc[va])) for m in members.values()], axis=0))
        print(f"seed {seed} done", flush=True)

    for s, seed in enumerate(SEEDS):
        print(f"  seed {seed}: full {_c_index_one(oof[s], t, e):.4f} proxy {_c_index_one(oof[s][proxy], t[proxy], e[proxy]):.4f}")

    # blend comparison: v8 (8 members) vs v8 + compact_ipcw (9 members)
    z = np.load(ROOT / "reports" / "models" / "tune_blend_oof_confirm.npz")
    base = [f"tuned_{k}" for k in ["xgb_cox", "xgb_aft", "cat_aft", "rsf", "coxnet"]]
    panel = np.load(ROOT / "reports" / "models" / "exp_v10_repeat.npz")["cold"]
    bio = np.load(ROOT / "reports" / "models" / "exp_v18_repeat.npz")["bio"]
    pair = np.load(ROOT / "reports" / "models" / "exp_v19_repeat.npz")["pair"]

    fb, pb, fa, pa = [], [], [], []
    for s in range(len(SEEDS)):
        oof8 = [z[k][s] for k in base] + [panel[s], bio[s], pair[s]]
        b8 = np.mean([rank01(v) for v in oof8], axis=0)
        b9 = np.mean([rank01(v) for v in oof8] + [rank01(oof[s])], axis=0)
        fb.append(_c_index_one(b8, t, e)); pb.append(_c_index_one(b8[proxy], t[proxy], e[proxy]))
        fa.append(_c_index_one(b9, t, e)); pa.append(_c_index_one(b9[proxy], t[proxy], e[proxy]))
    fb, pb, fa, pa = map(np.array, [fb, pb, fa, pa])
    print(f"\nv8 (8-model)            full {fb.mean():.4f}±{fb.std():.4f}  proxy {pb.mean():.4f}±{pb.std():.4f}")
    print(f"v8 + compact_ipcw (9)   full {fa.mean():.4f}±{fa.std():.4f}  proxy {pa.mean():.4f}±{pa.std():.4f}")
    print(f"paired delta            full {(fa-fb).mean():+.4f}  proxy {(pa-pb).mean():+.4f}")
    for s, seed in enumerate(SEEDS):
        print(f"  seed {seed}: full {fa[s]-fb[s]:+.4f}  proxy {pa[s]-pb[s]:+.4f}")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v21_compact.npz", compact=oof, proxy=proxy)


if __name__ == "__main__":
    main()
