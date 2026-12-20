"""Seed-42: recompute the 5 tuned models' OOF and test whether the MLPs lift the blend (diversity check)."""
import sys, time, json, warnings
import numpy as np
sys.path.insert(0, 'src')
warnings.filterwarnings('ignore')
from scipy.stats import rankdata
import models
from design_v3 import build_design_v3
from cv import make_folds
from metrics import _c_index_one
from common import trial_proxy_mask, rank01
from exp_v5_mlp import cox_mlp_predict, disc_mlp_predict

X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
t = y['PROGRESSDAY'].to_numpy(float); e = y['PROGRESS'].to_numpy(int); Xv = X.to_numpy(float)
proxy = trial_proxy_mask(X.index)
folds = make_folds(t, e, 5, 42)

def P(m):
    return json.load(open(f'reports/models/tune_{m}.json'))['best_params']

fitters = {
    'xgb_cox': lambda tr,va: models.xgb_cox(Xv[tr], t[tr], e[tr], Xv[va], **P('xgb_cox')),
    'xgb_aft': lambda tr,va: models.xgb_aft(Xv[tr], t[tr], e[tr], Xv[va], **P('xgb_aft')),
    'cat_aft': lambda tr,va: models.cat_aft(Xv[tr], t[tr], e[tr], Xv[va], **P('cat_aft')),
    'rsf':     lambda tr,va: models.rsf_fit(Xv[tr], t[tr], e[tr], Xv[va], **P('rsf')),
    'coxnet':  lambda tr,va: models.coxnet_fit(Xv[tr], t[tr], e[tr], Xv[va], **P('coxnet')),
    'cox_mlp': lambda tr,va: cox_mlp_predict(Xv[tr], t[tr], e[tr], Xv[va], seed=42),
    'disc_mlp':lambda tr,va: disc_mlp_predict(Xv[tr], t[tr], e[tr], Xv[va], seed=42),
}
oof = {}
t0 = time.time()
for name, fn in fitters.items():
    o = np.zeros(len(t))
    for tr, va in folds:
        o[va] = fn(tr, va)
    oof[name] = o
    print(f"{name:9s} full {_c_index_one(o,t,e):.4f} proxy {_c_index_one(o[proxy],t[proxy],e[proxy]):.4f} [{time.time()-t0:5.1f}s]", flush=True)

def blend_eval(names):
    b = np.mean([rank01(oof[n]) for n in names], axis=0)
    return _c_index_one(b, t, e), _c_index_one(b[proxy], t[proxy], e[proxy])

base = ['xgb_cox','xgb_aft','cat_aft','rsf','coxnet']
for extra in [[], ['cox_mlp'], ['disc_mlp'], ['cox_mlp','disc_mlp']]:
    f, p = blend_eval(base + extra)
    print(f"blend 5+{extra} -> full {f:.4f} proxy {p:.4f}")

np.savez_compressed('reports/models/exp_v5_mlp_blend42.npz',
                    **{k: oof[k] for k in oof}, proxy=proxy)
print('done', round(time.time()-t0,1))
