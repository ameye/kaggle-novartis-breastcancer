import glob, subprocess, sys
wh = sorted(glob.glob('/kaggle/input/**/*.whl', recursive=True))
print("wheels:", [w.split('/')[-1] for w in wh])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *wh], check=True)
import sklearn, sksurv, numpy as np
print("sklearn", sklearn.__version__, "| sksurv", sksurv.__version__)
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv
import catboost, lightgbm, xgboost
print("catboost", catboost.__version__, "| lightgbm", lightgbm.__version__, "| xgboost", xgboost.__version__)
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 20)); t = rng.integers(50, 500, 300).astype(float); e = rng.integers(0, 2, 300)
y = Surv.from_arrays(e.astype(bool), t)
GradientBoostingSurvivalAnalysis(n_estimators=20, max_depth=2).fit(X, y)
r = RandomSurvivalForest(n_estimators=10, min_samples_leaf=5).fit(X, y)
CoxnetSurvivalAnalysis(l1_ratio=0.5, n_alphas=5).fit(X, y)
# ensure the other libs still work after sklearn upgrade
from lightgbm import LGBMRegressor
LGBMRegressor(n_estimators=5, verbose=-1).fit(X, t)
from catboost import CatBoostRegressor
CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=5, verbose=0).fit(X, np.column_stack([t, np.where(e == 1, t, -1.0)]))
import xgboost as xgb
xgb.train(dict(objective="survival:cox", tree_method="hist"), xgb.DMatrix(X, label=np.where(e == 1, t, -t)), num_boost_round=5)
print("ALL OK — sksurv + sklearn 1.9.1 + xgb/cat/lgbm coexist")
