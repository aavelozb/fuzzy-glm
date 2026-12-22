# -*- coding: utf-8 -*-
"""Interactive alpha-cut fuzzy least squares.

At every level alpha the cut of the fuzzy regressor is the set of regressors of
the shapes in the cut, {X_gamma : gamma in Gamma_alpha}, instead of the two
bounds [X^L, X^U] of the non-interactive representation. The criterion adds the
residuals of these level models, averaged within each cut and integrated over
the levels with weights psi,

    J(theta) = sum_k psi_k (1/|Gamma_k|) sum_{gamma in Gamma_k} ||r - X_gamma theta||^2
             = ||r - Xbar theta||^2 + sum_gamma w_gamma ||(X_gamma - Xbar) theta||^2,

with w_gamma = sum_k psi_k 1{gamma in Gamma_k} / |Gamma_k| and Xbar = sum_gamma
w_gamma X_gamma. A spread weight omega multiplies the second term (omega = 1 is
the criterion above; omega = 0 leaves the amplitude unshrunk). With two members
per cut, the bounds, the criterion is that of Veloz et al. (2020).
"""
import numpy as np

from .afglm import AlphaFGLM


def cut_weights(mu, alphas, psi=None, dtype=np.float64):
    """w (M x V): weight of every candidate, sum_k psi_k 1{mu >= alpha_k} / |Gamma_k|.

    The most possible candidate belongs to every cut, so no cut is empty and the
    weights of a voxel add up to one. The analyses of the paper used
    dtype=np.float32; the default is now float64 (differences below 1e-6).
    """
    mu = np.atleast_2d(mu)
    M, V = mu.shape
    alphas = np.asarray(alphas, float)
    psi = np.full(len(alphas), 1.0 / len(alphas)) if psi is None else np.asarray(psi, float)
    mode = np.argmax(mu, axis=0)
    vi = np.arange(V)
    w = np.zeros((M, V), dtype)
    for a, ps in zip(alphas, psi):
        s = mu >= a
        s[mode, vi] = True
        w += (ps / s.sum(axis=0, dtype=dtype)) * s
    return w


def icut_fit(fg1, Y, H, mu, alphas, contrast, omega=0.0, psi=None, batch=40000):
    """Interactive alpha-cut estimate and its contrast t statistic.

    fg1: AlphaFGLM built with a single level (it provides the projection, the
    Gram blocks and the degrees of freedom); H: (M x n_h) candidates; mu: (M x V)
    possibility degrees. Returns dict(theta (p x V), t (V,), hbar (n_h x V)).
    """
    H = np.asarray(H, float)
    c = np.asarray(contrast, float)
    R = fg1.project(Y)
    V = R.shape[1]
    theta = np.empty((fg1.p, V)); t = np.empty(V); hbar = np.empty((H.shape[1], V))
    Q = np.einsum('mn,jknl,ml->mjk', H, fg1.G, H)                    # M p p, ||X_gamma||^2 blocks
    for b0 in range(0, V, batch):
        sl = slice(b0, min(V, b0 + batch))
        w = cut_weights(mu[:, sl], alphas, psi).astype(float)
        hb = H.T @ w                                                 # n_h B
        Rb = R[:, sl]
        # regressors of the mean shape; cheaper than the Gram blocks when n_h is large
        Xbar = np.stack([S @ hb for S in fg1.S])                     # p T B
        Am = np.einsum('jtv,ktv->vjk', Xbar, Xbar)                   # B p p
        A = Am if omega == 0 else (1.0 - omega) * Am + omega * np.einsum('mv,mjk->vjk', w, Q)
        b = np.einsum('jtv,tv->vj', Xbar, Rb)                        # B p
        Ai = np.linalg.pinv(A)
        th = np.einsum('vjk,vk->vj', Ai, b)
        rss = (Rb ** 2).sum(axis=0) - 2 * (th * b).sum(axis=1) + np.einsum('vj,vjk,vk->v', th, Am, th)
        s2 = np.maximum(rss, 0.0) / fg1.df
        Sig = s2[:, None, None] * (Ai @ Am @ np.transpose(Ai, (0, 2, 1)))
        theta[:, sl] = th.T
        t[sl] = AlphaFGLM.contrast_t(th.T, Sig, c)
        hbar[:, sl] = hb
    return dict(theta=theta, t=t, hbar=hbar)
