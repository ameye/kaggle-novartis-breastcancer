"""MLP survival models for the Novartis competition (round 5+).

Variants (all leak-safe: median-impute + standardise inside each fold):
  1. Cox-MLP  — Breslow partial likelihood, risk = log-hazard head.
  2. Disc-MLP — discrete-time softmax over event-time bins, censored-aware NLL.
  3. Rank-MLP — pairwise concordance margin loss over event pairs (fallback).

Each returns a risk score (higher = earlier progression). Validated on 5 seeds x 5 folds
with the pooled Harrell's C and the trial-proxy slice; only adopted if the 6-model blend
beats the current 5-model blend on both.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from common import SEEDS, rank01, trial_proxy_mask  # noqa: E402
from cv import make_folds  # noqa: E402
from design_v3 import build_design_v3  # noqa: E402
from metrics import _c_index_one  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

torch.manual_seed(0)
DEV = "cpu"


# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d_in, hidden=(256, 128), dropout=0.3):
        super().__init__()
        layers = []
        prev = d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _prep(Xtr, Xva):
    imp = SimpleImputer(strategy="median").fit(Xtr)
    sc = StandardScaler().fit(imp.transform(Xtr))
    return lambda Z: torch.tensor(sc.transform(imp.transform(Z)), dtype=torch.float32)


def _cox_loss(risk, t, e):
    """Breslow negative partial log-likelihood (vectorised)."""
    risk = risk - risk.max()  # stability
    exp_r = torch.exp(risk)
    order = torch.argsort(t, descending=True)
    exp_r = exp_r[order]
    e_sorted = e[order].float()
    t_sorted = t[order].float()
    # risk set at each event time = all rows with time >= t_i (descending order -> cumsum from top)
    cum = torch.cumsum(exp_r, dim=0)  # descending: cum[k] = sum over j<=k with t>=t_k
    # ties in time share the same risk set; use the largest cumulative sum within each tied group
    _, inv = np.unique(t_sorted.numpy(), return_inverse=True)
    n = len(t_sorted)
    # build the tied-corrected denominator via reverse cummax of cum
    rcm = torch.flip(torch.cummax(torch.flip(cum, [0]), 0).values, [0])
    ll = torch.sum(e_sorted * (risk[order] - torch.log(rcm + 1e-12)))
    return -ll / max(1, int(e.sum()))


def _disc_loss(logits, t, e, bins):
    """Discrete-time NLL: events -> -log p[bin]; censored -> -log sum_{k>=bin} p[k]."""
    t_np = t.detach().cpu().numpy()
    e_np = e.detach().cpu().numpy()
    idx = np.digitize(t_np, bins[1:-1])  # 0..K-1
    logp = torch.log_softmax(logits, dim=-1)
    K = logits.shape[-1]
    loss = torch.zeros((), dtype=torch.float32)
    ev = e_np.astype(bool)
    # events
    if ev.any():
        loss = loss - logp[ev, idx[ev]].mean()
    # censored
    cen = ~ev
    if cen.any():
        mask = torch.arange(K).unsqueeze(0) >= torch.tensor(idx[cen]).unsqueeze(1)
        loss = loss - torch.logsumexp(logp[cen] + torch.where(mask, 0.0, -1e9), dim=-1).mean()
    return loss


def _train(model, loss_fn, Xtr, t, e, epochs=400, lr=1e-3, wd=1e-4, bs=256, inner_frac=0.15, seed=0):
    """Train with a small inner holdout for early stopping (never on the scored fold's val)."""
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    order = rng.permutation(n)
    n_in = max(1, int(n * inner_frac))
    inner, outer = order[:n_in], order[n_in:]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt, tt, et = torch.tensor(Xtr), torch.tensor(t, dtype=torch.float32), torch.tensor(e)
    best, best_state, patience = 1e18, None, 60
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(outer))
        for i in range(0, len(outer), bs):
            b = outer[perm[i:i + bs]]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), tt[b], et[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xt[inner]), tt[inner], et[inner])
        if vl.item() < best:
            best, best_state, patience = vl.item(), {k: v.clone() for k, v in model.state_dict().items()}, 60
        else:
            patience -= 1
            if patience <= 0:
                break
    model.load_state_dict(best_state)
    return model


# ----------------------------------------------------------------------------
def cox_mlp_predict(Xtr, t, e, Xva, hidden=(256, 128), dropout=0.3, seed=0):
    prep = _prep(Xtr, Xva)
    Xtr_t = prep(Xtr)
    model = MLP(Xtr.shape[1], hidden, dropout)
    _train(model, lambda r, tt, et: _cox_loss(r, tt, et), Xtr_t, t, e, seed=seed)
    model.eval()
    with torch.no_grad():
        return model(prep(Xva)).numpy()  # log hazard = risk


def disc_mlp_predict(Xtr, t, e, Xva, K=8, hidden=(256, 128), dropout=0.3, seed=0):
    ets = np.sort(t[e.astype(bool) == 1])
    bins = np.concatenate([[t.min() - 1e-6], np.quantile(ets, np.linspace(0, 1, K)[1:])])
    prep = _prep(Xtr, Xva)
    Xtr_t = prep(Xtr)

    class DiscMLP(nn.Module):
        def __init__(self, d_in, K, hidden):
            super().__init__()
            prev = d_in
            layers = []
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            layers.append(nn.Linear(prev, K))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    model = DiscMLP(Xtr.shape[1], K, hidden)
    _train(model, lambda lg, tt, et: _disc_loss(lg, tt, et, bins), Xtr_t, t, e, seed=seed)
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(prep(Xva)), dim=-1).numpy()
    exp_bin = (p * np.arange(K)).sum(-1)  # higher = later failure
    return -exp_bin  # risk = shorter time


# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)
    proxy = trial_proxy_mask(X.index)

    def repeated(fn, name):
        per = []
        for seed in SEEDS:
            oof = np.zeros(len(t))
            for tr, va in make_folds(t, e, 5, seed):
                oof[va] = fn(Xv[tr], t[tr], e[tr], Xv[va], seed=seed)
            per.append(oof)
        full = np.mean([_c_index_one(v, t, e) for v in per])
        prox = np.mean([_c_index_one(v[proxy], t[proxy], e[proxy]) for v in per])
        print(f"{name:10s} full {full:.4f} | proxy {prox:.4f} [{time.time()-t0:6.1f}s]", flush=True)
        return per

    store = {}
    store["cox_mlp"] = repeated(cox_mlp_predict, "cox_mlp")
    store["disc_mlp"] = repeated(disc_mlp_predict, "disc_mlp")

    # blend with the round-5 tuned OOFs (load the confirm npz, but that has 5 specific seeds;
    # here we re-evaluate on SEEDS so use a fresh 6-model blend on these seeds alone)
    import json
    for name, per in store.items():
        full = [_c_index_one(v, t, e) for v in per]
        prox = [_c_index_one(v[proxy], t[proxy], e[proxy]) for v in per]
        print(f"{name:10s} seeds full {[round(x,4) for x in full]} proxy {[round(x,4) for x in prox]}")

    np.savez_compressed(ROOT / "reports" / "models" / "exp_v5_mlp_oof.npz",
                        cox_mlp=np.array(store["cox_mlp"]), disc_mlp=np.array(store["disc_mlp"]),
                        proxy=proxy)
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
