import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402

X, y, Xte, info = build_design_v3(drop_schedule=True, prune_min=8)
t = y["PROGRESSDAY"].to_numpy(float)
e = y["PROGRESS"].to_numpy(int)
Xv = X.to_numpy(float)
folds = make_folds(t, e, 5, 42)

try:
    import torch
    print("torch available:", torch.__version__)
except Exception as ex:
    print("torch NOT available:", type(ex).__name__, str(ex)[:100])

from catboost import CatBoostRegressor  # noqa: E402

# CatBoost SurvivalAft label encodings: [t, t] for event, [t, -1] for censored (instruction),
# and the [t, event] variant we tried earlier (which failed).
encodings = {
    "interval_t_minus1": np.column_stack([t, np.where(e == 1, t, -1.0)]),
    "interval_t_inf": np.column_stack([t, np.where(e == 1, t, np.inf)]),
    "event_indicator": np.column_stack([t, e]),
}
for name, yy in encodings.items():
    try:
        oof = np.zeros(len(t))
        t0 = time.time()
        for tr, va in folds[:2]:
            m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=300, depth=4,
                                  learning_rate=0.05, l2_leaf_reg=8.0, random_seed=42, thread_count=-1, verbose=0)
            m.fit(Xv[tr], yy[tr])
            oof[va] = m.predict(Xv[va])
        c1 = _c_index_one(oof[: len(np.concatenate([va for _, va in folds[:2]]))][:0], t[:0], e[:0]) if False else \
            _c_index_one(oof[np.concatenate([va for _, va in folds[:2]])], t[np.concatenate([va for _, va in folds[:2]])], e[np.concatenate([va for _, va in folds[:2]])])
        # both orientations on pooled 2 folds
        idx = np.concatenate([va for _, va in folds[:2]])
        c_pos = _c_index_one(oof[idx], t[idx], e[idx])
        c_neg = _c_index_one(-oof[idx], t[idx], e[idx])
        print(f"CatBoost SurvivalAft [{name}] 2-fold C: raw {c_pos:.4f} | negated {c_neg:.4f}  ({time.time()-t0:.0f}s)")
    except Exception as ex:
        print(f"CatBoost SurvivalAft [{name}] failed:", type(ex).__name__, str(ex)[:200])

# CatBoost Cox with 1-D signed label
try:
    oof = np.zeros(len(t))
    for tr, va in folds[:2]:
        m = CatBoostRegressor(loss_function="Cox", iterations=300, depth=4, learning_rate=0.05,
                              l2_leaf_reg=8.0, random_seed=42, thread_count=-1, verbose=0)
        m.fit(Xv[tr], np.where(e[tr] == 1, t[tr], -t[tr]).astype(float))
        oof[va] = m.predict(Xv[va])
    idx = np.concatenate([va for _, va in folds[:2]])
    print("CatBoost Cox signed-label 2-fold C:", round(_c_index_one(oof[idx], t[idx], e[idx]), 4))
except Exception as ex:
    print("CatBoost Cox signed-label failed:", type(ex).__name__, str(ex)[:200])
