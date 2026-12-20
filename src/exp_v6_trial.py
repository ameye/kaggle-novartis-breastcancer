"""Round 6 — trial-stratum specialisation.

Question: does training each family on the trial-proxy subset (META==1, ECOG<=1, complete
receptors, n=818) raise OOF Harrell's C **on that proxy slice** versus training on all 1,146?
If so, at inference we route STUDYTYPE=1 patients to proxy-trained members and STUDYTYPE=2 to
full-trained members (the metric averages the two strata 50/50, and the proxy is our best
surrogate for the unseen ST1 distribution).

Seed-42 screen first; the winning routing is then confirmed on 5 seeds x 5 folds.
"""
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

X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
t = y['PROGRESSDAY'].to_numpy(float); e = y['PROGRESS'].to_numpy(int); Xv = X.to_numpy(float)
proxy = trial_proxy_mask(X.index)
SEED = 42

def P(m):
    return json.load(open(f'reports/models/tune_{m}.json'))['best_params']

FIT = {
    'xgb_cox': lambda A,tt,ee,B: models.xgb_cox(A, tt, ee, B, **P('xgb_cox')),
    'xgb_aft': lambda A,tt,ee,B: models.xgb_aft(A, tt, ee, B, **P('xgb_aft')),
    'cat_aft': lambda A,tt,ee,B: models.cat_aft(A, tt, ee, B, **P('cat_aft')),
    'rsf':     lambda A,tt,ee,B: models.rsf_fit(A, tt, ee, B, **P('rsf')),
    'coxnet':  lambda A,tt,ee,B: models.coxnet_fit(A, tt, ee, B, **P('coxnet')),
}

# ---- Part A: proxy-trained models, OOF on the proxy slice ----
# folds stratified on the proxy subset itself
tp, ep = t[proxy], e[proxy]
Xp = Xv[proxy]
pfolds = make_folds(tp, ep, 5, SEED)
proxy_oof = {}
t0 = time.time()
for name, fn in FIT.items():
    o = np.zeros(len(tp))
    for tr, va in pfolds:
        o[va] = fn(Xp[tr], tp[tr], ep[tr], Xp[va])
    proxy_oof[name] = o
    print(f"proxy-trained {name:9s} proxy-slice C {_c_index_one(o, tp, ep):.4f} [{time.time()-t0:5.1f}s]", flush=True)

# reference: full-trained models' OOF on the proxy slice (recompute for exact apples-to-apples)
fullfolds = make_folds(t, e, 5, SEED)
full_oof_proxy = {}
for name, fn in FIT.items():
    o = np.zeros(len(t))
    for tr, va in fullfolds:
        o[va] = fn(Xv[tr], t[tr], e[tr], Xv[va])
    full_oof_proxy[name] = o[proxy]
    print(f"full-trained  {name:9s} proxy-slice C {_c_index_one(o[proxy], tp, ep):.4f} [{time.time()-t0:5.1f}s]", flush=True)

# ---- blends ----
def blend_c(oof_dict, names, tt, ee):
    b = np.mean([rank01(oof_dict[n]) for n in names], axis=0)
    return _c_index_one(b, tt, ee)

base = list(FIT)
print("\n-- proxy-slice C comparison (full-trained vs proxy-trained) --")
for name in base:
    print(f"{name:9s} full {_c_index_one(full_oof_proxy[name], tp, ep):.4f} | proxy-trained {_c_index_one(proxy_oof[name], tp, ep):.4f}")

print(f"\nproxy-slice blend, full-trained only : {blend_c(full_oof_proxy, base, tp, ep):.4f}")
print(f"proxy-slice blend, proxy-trained only: {blend_c(proxy_oof, base, tp, ep):.4f}")

# per-family routing weight sweep: mix[w] = (1-w)*rank(full) + w*rank(proxy)
print("\n-- per-family routing weight w on proxy slice (equal weights across families) --")
for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
    mix = {n: (1 - w) * rank01(full_oof_proxy[n]) + w * rank01(proxy_oof[n]) for n in base}
    print(f"  w={w:.2f} -> proxy-slice C {blend_c(mix, base, tp, ep):.4f}")

np.savez_compressed('reports/models/exp_v6_trial_seed42.npz',
                    **{f'proxy_{k}': v for k, v in proxy_oof.items()},
                    **{f'full_{k}': v for k, v in full_oof_proxy.items()},
                    proxy=proxy)
print('done', round(time.time()-t0, 1))
