"""Build notebook v9 from v8: add the leader's Compact_IPCW_P head (IPCW horizon classifiers +
pairwise ranker on the compact clinical set) as a 9th member (round 21: +0.0035/+0.0039, 5/5 seeds).

The head needs the leader's feature builder + model classes, so we bundle 5 self-contained modules
(common[rank01 only], features, k1, pub_models, our_heads) as an embedded dict written to a temp dir
at runtime — no name collisions with the flat notebook script.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V14 = ROOT / "references" / "leader_v14" / "novartis_bc_v14_patched.py"
SRC = ROOT / "notebooks" / "novartis_breastcancer_v8.ipynb"
OUT = ROOT / "notebooks" / "novartis_breastcancer_v9.ipynb"

# extract the leader's embedded modules
tree = ast.parse(V14.read_text())
mods = None
for node in tree.body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == "EMBEDDED_MODULES":
                mods = ast.literal_eval(node.value)
assert mods

MINIMAL_COMMON = '''import numpy as np
import pandas as pd

def rank01(x):
    return pd.Series(np.asarray(x, float)).rank(method="average").values / max(len(x), 1)
'''

CH_MODULES = {
    "common.py": MINIMAL_COMMON,
    "features.py": mods["features.py"],
    "k1.py": mods["k1.py"],
    "pub_models.py": mods["pub_models.py"],
    "our_heads.py": mods["our_heads.py"],
}

CH_CELL = '''# ===== leader's compact-clinical head (Compact_IPCW_P) — bundled modules =====
import sys as _sys, tempfile as _tf
from pathlib import Path as _P
CH_MODULES = %s
_chdir = _tf.mkdtemp(prefix="ch_mods_")
for _fn, _txt in CH_MODULES.items():
    (_P(_chdir) / _fn).write_text(_txt)
_sys.path.insert(0, _chdir)
import our_heads as choh

from scipy.stats import norm


def _ch_probit(a):
    a = np.asarray(a, float)
    n = len(a)
    if n <= 4:
        return (rankdata(a) - 0.5) / n
    r = rankdata(a, method="average")
    return norm.ppf(np.clip((r - 0.5) / n, 1e-4, 1.0 - 1e-4))
''' % repr(CH_MODULES)

OOF_INSERT_AFTER = 'oof["pair"] = np.zeros(len(X))'
OOF_INSERT = OOF_INSERT_AFTER + '''

# compact-clinical head (leader Compact_IPCW_P)
_ch_tabs = {tt: pd.read_csv(DATA / "train" / f"{tt}.csv", dtype={"USUBJID": "string"})
            for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
CHF = choh.build_features(train_raw, _ch_tabs).reset_index(drop=True)
CHF = CHF[choh.usable(CHF)]
CH_MEMBERS = choh.our_members()
t_res = np.maximum(t - 99.0, 1.0)
oof["compact"] = np.zeros(len(X))'''

OOF_LOOP_AFTER = '    oof["pair"][va] = pair_logit_predict(B[tr], t[tr], e[tr], B[va])'
OOF_LOOP_INSERT = (OOF_LOOP_AFTER +
    '\n    for _m in CH_MEMBERS.values():'
    '\n        _m.fit(CHF.iloc[tr], t_res[tr], e[tr])'
    '\n    oof["compact"][va] = _ch_probit(np.mean([_ch_probit(_m.predict(CHF.iloc[va])) for _m in CH_MEMBERS.values()], axis=0))')

TEST_INSERT_AFTER = 'scores["pair"] = pair_bagged(seeds=(SEED,))'
TEST_INSERT = TEST_INSERT_AFTER + '''

# compact-clinical head (leader Compact_IPCW_P) — test prediction
_ch_tabs_te = {tt: pd.read_csv(DATA / "test" / f"{tt}.csv", dtype={"USUBJID": "string"})
               for tt in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
CHFT = choh.build_features(test_raw, _ch_tabs_te).reset_index(drop=True)
CHFT = CHFT.reindex(columns=CHF.columns)


def compact_bagged(seeds=(SEED,)):
    acc = []
    for sd in seeds:
        for tr, va in make_folds(t, e, 5, sd):
            for _m in CH_MEMBERS.values():
                _m.fit(CHF.iloc[tr], t_res[tr], e[tr])
            p = _ch_probit(np.mean([_ch_probit(_m.predict(CHFT)) for _m in CH_MEMBERS.values()], axis=0))
            acc.append((p - p.mean()) / (p.std() + 1e-12))
    return np.mean(acc, axis=0)


scores["compact"] = compact_bagged(seeds=(SEED,))'''

NOTE = """\n- **v9 — leader's Compact_IPCW_P head.** The leaderboard #1's single strongest component — IPCW
  CatBoost horizon classifiers (7 horizons x 3 seeds) on a compact clinical set (CLIN/CLIN_MEAS) plus
  a pairwise ranker — added as a 9th equal-weight member. 5-seed: +0.0035 full / +0.0039 proxy, all
  seeds positive (standalone 0.6565/0.6455, higher than every v8 member).\n"""


def main():
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]

    oof_i = final_i = None
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "oof[\"pair\"] = np.zeros(len(X))" in src and "blend_oof" in src:
            oof_i = i
        if "def stratum_rank_blend" in src:
            final_i = i
    assert oof_i is not None and final_i is not None, (oof_i, final_i)

    ch = {"cell_type": "code", "execution_count": None, "metadata": {},
          "outputs": [], "source": CH_CELL.splitlines(keepends=True)}
    cells.insert(oof_i, ch)
    oof_i += 1
    final_i += 1

    # patch OOF cell
    oof_src = "".join(cells[oof_i]["source"])
    assert OOF_INSERT_AFTER in oof_src, "OOF anchor 1 missing"
    assert OOF_LOOP_AFTER in oof_src, "OOF anchor 2 missing"
    oof_src = oof_src.replace(OOF_INSERT_AFTER, OOF_INSERT, 1)
    oof_src = oof_src.replace(OOF_LOOP_AFTER, OOF_LOOP_INSERT, 1)
    cells[oof_i]["source"] = oof_src.splitlines(keepends=True)

    # patch test cell
    test_src = "".join(cells[final_i]["source"])
    assert TEST_INSERT_AFTER in test_src, "test anchor missing"
    test_src = test_src.replace(TEST_INSERT_AFTER, TEST_INSERT, 1)
    cells[final_i]["source"] = test_src.splitlines(keepends=True)

    cells[0]["source"] = [s.replace("v8", "v9").replace("(v8)", "(v9)") for s in cells[0]["source"]]
    for i, c in enumerate(cells):
        if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 8"):
            c["source"] = c["source"] + NOTE.splitlines(keepends=True)
            break

    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    OUT.write_text(json.dumps(nb, indent=1))
    print("wrote", OUT, "| cells:", len(cells))

    script = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    (ROOT / "notebooks" / "_smoke_test_v9.py").write_text(script)
    print("wrote smoke-test script")


if __name__ == "__main__":
    main()
