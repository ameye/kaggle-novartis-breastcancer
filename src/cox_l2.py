"""Zero-dependency L2-penalised (ridge) Cox PH — pure NumPy/SciPy (Breslow ties).

Offline-safe replacement for scikit-survival's Coxnet on Kaggle (no internet, no sksurv).
Analytic gradient; L-BFGS-B. Preprocessing (median imputation, missing indicators,
standardisation) is fit inside each training fold.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _neg_loglik_grad(beta, X, t, e, l2):
    eta = np.clip(X @ beta, -50, 50)
    w = np.exp(eta)
    order = np.argsort(-t, kind="mergesort")  # descending time
    Xs = X[order]
    ws = w[order]
    es = e[order].astype(float)
    ts = t[order]
    cw = np.cumsum(ws)
    uniq_end = np.r_[np.nonzero(ts[:-1] != ts[1:])[0], len(ts) - 1]
    grp_end = np.repeat(uniq_end, np.diff(np.r_[-1, uniq_end]))
    S = cw[grp_end]
    cwx = np.cumsum(ws[:, None] * Xs, axis=0)
    P = cwx[grp_end] / S[:, None]
    negll = -float(np.sum(es * (eta[order] - np.log(S + 1e-12)))) + 0.5 * l2 * float(np.sum(beta * beta))
    grad = -np.sum(es[:, None] * (Xs - P), axis=0) + l2 * beta
    return negll, grad


class L2Cox:
    """Median-impute + missing indicators + standardise + L2 Cox (Breslow ties)."""

    def __init__(self, l2=10.0, max_iter=300):
        self.l2 = l2
        self.max_iter = max_iter

    def fit(self, X, t, e):
        X = np.asarray(X, float)
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        miss_cols = np.where(np.isnan(X).any(axis=0))[0]
        self.miss_cols = miss_cols
        Xi = np.where(np.isnan(X), self.med, X)
        if len(miss_cols):
            M = np.isnan(X[:, miss_cols]).astype(float)
            # drop indicators that are constant in this training fold
            keep = M.std(axis=0) > 0
            self.miss_cols = miss_cols[keep]
            Xi = np.hstack([Xi, M[:, keep]])
        self.mean = Xi.mean(axis=0)
        self.std = Xi.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        Xs = (Xi - self.mean) / self.std
        self.n_features_in_ = X.shape[1]
        d = Xs.shape[1]
        res = minimize(_neg_loglik_grad, np.zeros(d), args=(Xs, np.asarray(t, float), np.asarray(e, float), self.l2),
                       jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x
        self.opt_ = res
        return self

    def _transform(self, X):
        X = np.asarray(X, float)
        Xi = np.where(np.isnan(X), self.med, X)
        if len(self.miss_cols):
            M = np.isnan(X[:, self.miss_cols]).astype(float)
            Xi = np.hstack([Xi, M])
        return (Xi - self.mean) / self.std

    def predict(self, X):
        """Risk score: higher = higher hazard."""
        return self._transform(X) @ self.coef_


def fit_predict_l2cox(Xtr, t, e, Xva, l2=10.0):
    m = L2Cox(l2=l2).fit(Xtr, t, e)
    return m.predict(Xva), m
