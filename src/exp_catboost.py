"""Quick CatBoost SurvivalAft test + XGB importance audit (fixed feature names)."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cv import make_folds  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from run_models import build_design  # noqa: E402
from exp_v2 import add_extra, xgb_predict  # noqa: E402

OUT = ROOT / "reports" / "models"

Xd, y, Xted, _ = build_design()
t = y["PROGRESSDAY"].to_numpy(float)
e = y["PROGRESS"].to_numpy(int)
Xdf = add_extra(Xd)
folds = make_folds(t, e, n_splits=5, seed=42)
X = Xdf.to_numpy(float)

# ---- importance audit with correct feature names
dtr = xgb.DMatrix(X, label=np.where(e == 1, t, -t), missing=np.nan, feature_names=list(Xdf.columns))
p = dict(objective="survival:cox", eta=0.02, max_depth=3, subsample=0.9, colsample_bytree=0.2,
         min_child_weight=5, reg_lambda=1.0, tree_method="hist", seed=42)
bst = xgb.train(p, dtr, num_boost_round=800)
imp = pd.Series(bst.get_score(importance_type="gain")).sort_values(ascending=False)
imp = imp / imp.sum()
imp.name = "gain_share"
imp.to_csv(OUT / "importance_v2_gain.csv")
print("top 25 features by gain share:")
print(imp.head(25).round(4).to_string())

def grp(c):
    for pre, name in [("VS_", "vitals"), ("ECG_", "ECG"), ("ECOG", "ECOG"), ("QS1_", "QoL"), ("QS2_", "QoL"),
                      ("PM_", "prior therapy"), ("PR_", "prior therapy"), ("PS_", "prior therapy")]:
        if c.startswith(pre):
            return name
    if c.startswith(("SAE", "CTC", "MH", "CM", "has_")):
        return "safety/history counts"
    for cat in ["ETHNIC", "AGEGROUP", "STAGEINIT", "STAGEBSL", "HISTGRAD", "MENOSTAT"]:
        if c.startswith(cat + "_"):
            return "baseline"
    return "baseline"

g = imp.groupby(imp.index.map(grp)).sum().sort_values(ascending=False)
print("\nimportance by block:")
print(g.round(3).to_string())
g.to_csv(OUT / "importance_v2_by_block.csv")

# ---- CatBoost SurvivalAft
try:
    from catboost import CatBoostRegressor
    t0 = time.time()
    oof = np.zeros(len(X))
    for k, (tr, va) in enumerate(folds):
        m = CatBoostRegressor(loss_function="SurvivalAft", iterations=500, depth=4,
                              learning_rate=0.05, l2_leaf_reg=8.0, random_seed=42,
                              thread_count=-1, verbose=0)
        m.fit(X[tr], np.column_stack([t[tr], e[tr]]))
        pred = m.predict(X[va])
        # choose orientation from first fold (higher pred = longer survival -> risk = -pred)
        sign = 1.0
        if k == 0:
            c1 = _c_index_one(pred, t[va], e[va])
            c2 = _c_index_one(-pred, t[va], e[va])
            sign = -1.0 if c1 < c2 else 1.0
            print("catboost fold0 orientation: raw C", round(c1, 4), "neg C", round(c2, 4), "-> sign", sign)
        oof[va] = sign * pred
    sc = _c_index_one(oof, t, e)
    print(f"CatBoost SurvivalAft OOF C={sc:.4f}  ({time.time()-t0:.1f}s)")
    np.save(OUT / "oof_catboost.npy", oof)
except Exception as ex:
    print("catboost failed:", type(ex).__name__, str(ex)[:300])
