# -*- coding: utf-8 -*-
"""The alpha-cut fuzzy GLM (alpha-FGLM) with crisp data and fuzzy regressors.

Estimation minimizes the integrated mean-spread criterion
    J(theta) = sum_a w_a [ ||r - X^m(a) theta||^2 + theta_a ||X^s(a) theta||^2 ],
with X^m = (X^L + X^U)/2 and X^s = X^U - X^L. The criterion of the PhD
thesis, sum_a w_a [||r - X^L theta||^2 + ||r - X^U theta||^2], is the case
theta_a = 1/4 (up to the factor 2). Everything is computed in the metric of
the nuisance projector M_W and vectorized over voxels through the Gram
blocks S_j' S_k of the convolution operators, so that a voxel-wise fuzzy HRF
costs only n_h-dimensional quadratic forms.
"""
import numpy as np
from numpy.linalg import pinv, matrix_rank

from .design import residual_projector


class AlphaFGLM:
    def __init__(self, U_list, W, alphas, theta_alpha=0.0, weights=None, K=None):
        U_list = [np.asarray(U, float) for U in U_list]
        W = np.asarray(W, float)
        self.K = None if K is None else np.asarray(K, float)
        if self.K is not None:
            U_list = [self.K @ U for U in U_list]
            W = self.K @ W
        self.T, self.p = W.shape[0], len(U_list)
        self.k_w = matrix_rank(W)
        self.MW = residual_projector(W)
        self.S = [self.MW @ U for U in U_list]
        self.n_h = U_list[0].shape[1]
        self.G = np.array([[Sj.T @ Sk for Sk in self.S] for Sj in self.S])  # p p n_h n_h
        self.alphas = np.asarray(alphas, float)
        n_a = len(self.alphas)
        self.w = np.full(n_a, 1.0 / n_a) if weights is None else np.asarray(weights, float)
        self.theta_alpha = np.full(n_a, float(theta_alpha)) if np.isscalar(theta_alpha) \
            else np.asarray(theta_alpha, float)
        self.df = self.T - self.k_w - self.p

    def project(self, Y):
        Y = np.asarray(Y, float)
        Y = Y[:, None] if Y.ndim == 1 else Y
        if self.K is not None:
            Y = self.K @ Y
        return self.MW @ Y

    @staticmethod
    def _expand(h, n_a, V):
        """Broadcast an HRF specification to shape (n_alpha, n_h, V)."""
        h = np.asarray(h, float)
        if h.ndim == 1:
            return np.broadcast_to(h[None, :, None], (n_a, h.shape[0], V))
        if h.ndim == 2 and h.shape[0] == n_a:      # (n_alpha, n_h), shared
            return np.broadcast_to(h[:, :, None], (n_a, h.shape[1], V))
        if h.ndim == 2:                            # (n_h, V), per voxel, crisp
            return np.broadcast_to(h[None], (n_a, h.shape[0], V))
        return h

    def fit(self, Y, hL, hU, contrast=None):
        """Estimate theta (p x V), its covariance and t statistics.

        hL, hU: (n_alpha, n_h, V), (n_alpha, n_h), (n_h, V) or (n_h,).
        """
        R = self.project(Y)
        V = R.shape[1]
        n_a = len(self.alphas)
        hL = self._expand(hL, n_a, V)
        hU = self._expand(hU, n_a, V)
        hm = 0.5 * (hL + hU)
        hs = hU - hL
        C = np.stack([S.T @ R for S in self.S])                     # p n_h V
        A = (np.einsum('a,anv,jknm,amv->jkv', self.w, hm, self.G, hm)
             + np.einsum('a,anv,jknm,amv->jkv', self.w * self.theta_alpha, hs, self.G, hs))
        b = np.einsum('a,anv,jnv->jv', self.w, hm, C)
        At = np.transpose(A, (2, 0, 1))                              # V p p
        Ainv = np.linalg.pinv(At)                                    # V p p
        theta = np.einsum('vjk,kv->jv', Ainv, b)                     # p V
        hbar = np.einsum('a,anv->nv', self.w, hm)                    # n_h V
        BBt = np.einsum('jknm,nv,mv->jkv', self.G, hbar, hbar)       # p p V
        Xbar_r = np.einsum('nv,jnv->jv', hbar, C)                    # p V
        rss = ((R ** 2).sum(axis=0) - 2 * (theta * Xbar_r).sum(axis=0)
               + np.einsum('jv,jkv,kv->v', theta, BBt, theta))
        s2 = np.maximum(rss, 0.0) / self.df
        BBt_t = np.transpose(BBt, (2, 0, 1))
        Sigma = s2[:, None, None] * (Ainv @ BBt_t @ np.transpose(Ainv, (0, 2, 1)))
        out = dict(theta=theta, s2=s2, Sigma=Sigma, df=self.df)
        if contrast is not None:
            out["t"] = self.contrast_t(theta, Sigma, contrast)
        return out

    @staticmethod
    def contrast_t(theta, Sigma, c):
        c = np.asarray(c, float)
        num = c @ theta
        var = np.einsum('j,vjk,k->v', c, Sigma, c)
        return num / np.sqrt(np.maximum(var, 1e-300))

    def crisp(self, Y, h, contrast=None):
        """Ordinary GLM with a crisp HRF h ((n_h,) or (n_h, V))."""
        return self.fit(Y, h, h, contrast)

    def bound_t(self, Y, hL, hU, contrast):
        """t statistic of the pure lower and upper bound models at every level.

        Returns an array (n_alpha, 2, V) with [:, 0] for X^L(alpha) and
        [:, 1] for X^U(alpha); the fuzzy t statistic of the thesis is the
        envelope of these values.
        """
        R = self.project(Y)
        V = R.shape[1]
        n_a = len(self.alphas)
        hL = self._expand(hL, n_a, V)
        hU = self._expand(hU, n_a, V)
        C = np.stack([S.T @ R for S in self.S])
        out = np.empty((n_a, 2, V))
        for i in range(n_a):
            for j, hb in enumerate((hL[i], hU[i])):
                A = np.einsum('nv,jknm,mv->jkv', hb, self.G, hb)
                bb = np.einsum('nv,jnv->jv', hb, C)
                Ainv = np.linalg.pinv(np.transpose(A, (2, 0, 1)))
                th = np.einsum('vjk,kv->jv', Ainv, bb)
                rss = (R ** 2).sum(axis=0) - (th * bb).sum(axis=0)
                s2 = np.maximum(rss, 0) / self.df
                Sig = s2[:, None, None] * Ainv
                out[i, j] = self.contrast_t(th, Sig, contrast)
        return out


class BasisGLM:
    """GLM whose hemodynamic regressors are S_j B (basis B of n_h x q).

    Provides the t statistic of the first basis coefficient (canonical plus
    derivatives) and the F statistic of the whole basis of a contrast of
    conditions (FIR detection).
    """

    def __init__(self, U_list, W, B, K=None):
        U_list = [np.asarray(U, float) for U in U_list]
        W = np.asarray(W, float)
        if K is not None:
            U_list = [K @ U for U in U_list]
            W = K @ W
        self.K = K
        self.T, self.p, self.q = W.shape[0], len(U_list), B.shape[1]
        self.k_w = matrix_rank(W)
        self.MW = residual_projector(W)
        self.X = np.hstack([self.MW @ U @ B for U in U_list])    # T x pq
        self.P = pinv(self.X)
        self.XtXi = pinv(self.X.T @ self.X)
        self.df = self.T - self.k_w - self.X.shape[1]

    def fit(self, Y, contrast=None):
        Y = np.asarray(Y, float)
        Y = Y[:, None] if Y.ndim == 1 else Y
        if self.K is not None:
            Y = self.K @ Y
        R = self.MW @ Y
        coef = self.P @ R                                           # pq x V
        E = R - self.X @ coef
        s2 = (E ** 2).sum(axis=0) / self.df
        out = dict(coef=coef, s2=s2, df=self.df)
        if contrast is not None:
            c = np.asarray(contrast, float)
            # t of the first basis function under the condition contrast
            cc = np.zeros(self.p * self.q)
            cc[::self.q] = c
            num = cc @ coef
            out["t"] = num / np.sqrt(s2 * (cc @ self.XtXi @ cc))
            # F statistic over the q basis functions of the contrast
            Cm = np.zeros((self.q, self.p * self.q))
            for j in range(self.p):
                Cm[:, j * self.q:(j + 1) * self.q] = c[j] * np.eye(self.q)
            Cb = Cm @ coef                                          # q x V
            Mi = pinv(Cm @ self.XtXi @ Cm.T)
            out["F"] = (Cb * (Mi @ Cb)).sum(axis=0) / (self.q * s2)
            out["F_df"] = (self.q, self.df)
        return out
