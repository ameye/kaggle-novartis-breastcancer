"""Round 6b — learning-to-rank survival.

The metric is a concordance index. Rather than likelihood objectives, train rankers that push
each EVENT patient above its comparable risk set (permissible pairs per the spec:
t_j > t_i, or t_j == t_i with e_j == 0). At inference the ranker's pointwise score is the risk.

Constructs per-event "queries": query i = [event patient i (label 1), all comparable j (label 0)].
Group sizes = query sizes. LightGBM lambdarank + XGBoost rank:pairwise. Seed-42 screen, then
5 x 5 confirm if competitive.
"""
import sys, time, warnings
import numpy as np
sys.path.insert(0, 'src')
warnings.filterwarnings('ignore')
from scipy.stats import rankdata
from design_v3 import build_design_v3
from cv import make_folds
from metrics import _c_index_one
from common import trial_proxy_mask, rank01

X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
t = y['PROGRESSDAY'].to_numpy(float); e = y['PROGRESS'].to_numpy(int); Xv = X.to_numpy(np.float32)
proxy = trial_proxy_mask(X.index)
SEED = 42


def build_rank_rows(Xtr, ttr, etr):
    ev_idx = np.where(etr == 1)[0]
    Xi, Xj, lab, grp = [], [], [], []
    for i in ev_idx:
        ti = ttr[i]
        comp = np.where((ttr > ti) | ((ttr == ti) & (etr == 0)))[0]
        comp = comp[comp != i]
        if len(comp) == 0:
            continue
        Xi.append(Xtr[i]); Xj.append(Xtr[comp])
        lab.append(1); lab.append(np.zeros(len(comp), np.int32))
        grp.append(1 + len(comp))
    Xr = np.vstack([np.array(Xi)] + Xj)
    return Xr, np.concatenate(lab), np.array(grp, np.int32)


def lgb_rank_predict(Xtr, ttr, etr, Xva, n_est=400, lr=0.05, leaves=31):
    import lightgbm as lgb
    Xr, yr, grp = build_rank_rows(Xtr, ttr, etr)
    m = lgb.LGBMRanker(objective='lambdarank', metric='ndcg', n_estimators=n_est, learning_rate=lr,
                       num_leaves=leaves, min_child_samples=20, label_gain=[0, 1], n_jobs=-1,
                       random_state=SEED, verbosity=-1)
    m.fit(Xr, yr, group=grp)
    return m.predict(Xva)


def xgb_rank_predict(Xtr, ttr, etr, Xva, n_est=400, lr=0.05, max_depth=4):
    import xgboost as xgb
    Xr, yr, grp = build_rank_rows(Xtr, ttr, etr)
    d = xgb.DMatrix(Xr, label=yr, missing=np.nan)
    d.set_group(grp)
    p = dict(objective='rank:pairwise', eval_metric='ndcg@10', eta=lr, max_depth=max_depth,
             subsample=0.9, colsample_bytree=0.3, min_child_weight=5, tree_method='hist', seed=SEED)
    m = xgb.train(p, d, num_boost_round=n_est)
    return m.predict(xgb.DMatrix(Xva, missing=np.nan))


t0 = time.time()
folds = make_folds(t, e, 5, SEED)
for name, fn in [('lgb_rank', lgb_rank_predict), ('xgb_rank', xgb_rank_predict)]:
    o = np.zeros(len(t))
    for tr, va in folds:
        o[va] = fn(Xv[tr], t[tr], e[tr], Xv[va])
    print(f"{name:9s} full {_c_index_one(o, t, e):.4f} proxy {_c_index_one(o[proxy], t[proxy], e[proxy]):.4f} "
          f"[{time.time()-t0:6.1f}s]", flush=True)
    np.save(f'reports/models/exp_v7_{name}_seed42_oof.npy', o)
print('done', round(time.time()-t0, 1))
