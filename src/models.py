"""Model fitters shared by the experiment scripts.

Every fitter has the signature ``fn(X_train, t_train, e_train, X_valid) -> risk score`` where a
higher score means higher progression risk. CatBoost and scikit-survival are imported lazily so the
module loads in environments that lack either.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from common import SEED
from cv import make_folds
from metrics import _c_index_one

COX_PARAMS = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.02, max_depth=3,
                  subsample=0.9, colsample_bytree=0.2, min_child_weight=5, reg_lambda=1.0,
                  tree_method="hist", seed=SEED)
AFT_PARAMS = dict(objective="survival:aft", eval_metric="aft-nloglik", eta=0.02, max_depth=2,
                  subsample=0.7, colsample_bytree=0.2, min_child_weight=15, reg_lambda=10.0,
                  tree_method="hist", seed=SEED)
ROUNDS = 800


def xgb_cox(Xtr, t, e, Xva, rounds=ROUNDS, **over):
    params = {**COX_PARAMS, **over}
    d = xgb.DMatrix(Xtr, label=np.where(e == 1, t, -t), missing=np.nan)
    return xgb.train(params, d, num_boost_round=rounds).predict(xgb.DMatrix(Xva, missing=np.nan))


def xgb_aft(Xtr, t, e, Xva, rounds=ROUNDS, **over):
    params = {**AFT_PARAMS, **over}
    d = xgb.DMatrix(Xtr, missing=np.nan)
    d.set_float_info("label_lower_bound", t.astype(float))
    d.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    return -xgb.train(params, d, num_boost_round=rounds).predict(xgb.DMatrix(Xva, missing=np.nan))


XGB_FITTERS = {"cox": xgb_cox, "aft": xgb_aft}


def cat_aft(Xtr, ttr, etr, Xva, dist="Normal", scale=1.0, iters=300, depth=4, learning_rate=0.05,
            l2_leaf_reg=8.0):
    """CatBoost SurvivalAft with interval labels [t, t] for events and [t, -1] for censored rows."""
    from catboost import CatBoostRegressor

    labels = np.column_stack([ttr, np.where(etr == 1, ttr, -1.0)])
    model = CatBoostRegressor(loss_function=f"SurvivalAft:dist={dist};scale={scale}", iterations=iters,
                              depth=depth, learning_rate=learning_rate, l2_leaf_reg=l2_leaf_reg,
                              random_seed=SEED, thread_count=3, verbose=0)
    model.fit(Xtr, labels)
    return -model.predict(Xva)


def rsf_fit(Xtr, ttr, etr, Xva, n_estimators=500, min_samples_leaf=15, max_features="sqrt"):
    from sklearn.impute import SimpleImputer
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv

    imp = SimpleImputer(strategy="median").fit(Xtr)
    model = RandomSurvivalForest(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                 max_features=max_features, n_jobs=-1, random_state=SEED)
    model.fit(imp.transform(Xtr), Surv.from_arrays(etr.astype(bool), ttr))
    return model.predict(imp.transform(Xva))


def gbsa_fit(Xtr, ttr, etr, Xva, **params):
    from sklearn.impute import SimpleImputer
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis
    from sksurv.util import Surv

    imp = SimpleImputer(strategy="median").fit(Xtr)
    model = GradientBoostingSurvivalAnalysis(random_state=SEED, **params)
    model.fit(imp.transform(Xtr), Surv.from_arrays(etr.astype(bool), ttr))
    return model.predict(imp.transform(Xva))


def coxnet_fit(Xtr, ttr, etr, Xva, l1_ratio=0.5, alpha_min_ratio=0.02):
    """Coxnet with the penalty chosen by 3-fold inner CV on the training rows."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv

    pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    Xt = pre.fit_transform(Xtr)
    model = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, n_alphas=30, alpha_min_ratio=alpha_min_ratio,
                                   max_iter=100000)
    model.fit(Xt, Surv.from_arrays(etr.astype(bool), ttr))
    inner = make_folds(ttr, etr, 3, SEED)
    best = None
    for alpha in model.alphas_:
        score = float(np.mean([_c_index_one(model.predict(pre.transform(Xtr[iv]), alpha=alpha), ttr[iv], etr[iv])
                               for _, iv in inner]))
        if best is None or score > best[1]:
            best = (alpha, score)
    return model.predict(pre.transform(Xva), alpha=best[0])
