# -*- coding: utf-8 -*-
"""Lagrange multiplier (score) sweep over a family of candidate HRFs.

For every candidate h_gamma the GLM with regressors S_j h_gamma (one per
condition) and nuisance W is fitted, and the LM statistic of Cassidy et al.
(2012) measures how much HRF-shaped structure remains in the residual,
using a Laguerre basis as the flexible alternative. The sweep is vectorized
over voxels: Y is a T x V matrix.

Two forms of the statistic are available.

form="regression" (default). The regression form of the LM statistic when the
candidates belong to the span of the convolved basis Z,
    V(gamma) = df * (1 - RSS_Z / RSS_gamma),
with RSS_Z computed once from an orthonormal basis of span(Z). V is an
increasing function of RSS_gamma by construction, so the mode of the sweep is
the least-squares shape. A candidate at a small distance from the span (see
the attribute off_span) is treated as a member of it.

form="pinv". The quadratic form e' Z (Z' M Z)^+ Z' e / s2 with
pinv(rcond=1e-10), as used until December 2026. Z' M Z has the squared
condition number of the basis, and the truncation drops a number of
directions that depends on the candidate, so V is not a function of
RSS_gamma. Kept only to reproduce earlier results.
"""
import numpy as np
from numpy.linalg import pinv, matrix_rank, svd
from scipy import stats

from .design import residual_projector
from .hrf import laguerre_basis


class LMSweep:
    def __init__(self, U_list, W, H, gamma, t_h, q=14, a=5.0, K=None, form="regression"):
        assert form in ("regression", "pinv"), form
        self.form = form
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
        self.H = np.asarray(H, float)
        self.gamma = np.asarray(gamma, float)
        if self.gamma.ndim == 1:
            self.gamma = self.gamma[:, None]
        self.d = self.gamma.shape[1]
        self.M = self.H.shape[0]
        self.Gb = laguerre_basis(t_h, q, a)                     # n_h x q
        self.Zp = np.hstack([S @ self.Gb for S in self.S])      # T x pq
        self.QZ = self._orthonormal(self.Zp)                    # T x rank(Z)
        self.X, self.P, self.MZ, self.Ginv = [], [], [], []
        for h in self.H:
            X = np.column_stack([S @ h for S in self.S])
            P = pinv(X)
            self.X.append(X); self.P.append(P)
            if form == "pinv":
                MZ = self.Zp - X @ (P @ self.Zp)
                self.MZ.append(MZ)
                self.Ginv.append(pinv(MZ.T @ MZ, rcond=1e-10))
        # relative distance of every candidate design to span(Z)
        self.off_span = np.array([np.linalg.norm(X - self.QZ @ (self.QZ.T @ X)) / np.linalg.norm(X)
                                  for X in self.X])
        self.r_dof = (matrix_rank(self.MZ[0].T @ self.MZ[0]) if form == "pinv"
                      else self.QZ.shape[1] - self.p)
        self.df = self.T - self.k_w - self.p

    @staticmethod
    def _orthonormal(A, tol=1e-9):
        U, s, _ = svd(A, full_matrices=False)
        return U[:, s > tol * s[0]]

    def _rss_z(self, R):
        """Residual sum of squares of the regression on span(Z), for every voxel."""
        return (R ** 2).sum(axis=0) - ((self.QZ.T @ R) ** 2).sum(axis=0)

    # ------------------------------------------------------------------
    def project(self, Y):
        Y = np.asarray(Y, float)
        Y = Y[:, None] if Y.ndim == 1 else Y
        if self.K is not None:
            Y = self.K @ Y
        return self.MW @ Y

    def sweep(self, Y, return_coef=False):
        """LM statistic V (M x V) of every candidate for every voxel."""
        R = self.project(Y)
        V = np.empty((self.M, R.shape[1]))
        coef = np.empty((self.M, self.p, R.shape[1]))
        if self.form == "pinv":
            for m in range(self.M):
                c = self.P[m] @ R
                E = R - self.X[m] @ c
                s2 = (E ** 2).sum(axis=0) / self.df
                u = self.MZ[m].T @ R
                V[m] = (u * (self.Ginv[m] @ u)).sum(axis=0) / np.maximum(s2, 1e-300)
                coef[m] = c
            return (V, coef) if return_coef else V
        tot = (R ** 2).sum(axis=0)
        rss_z = self._rss_z(R)
        for m in range(self.M):
            c = self.P[m] @ R
            rss = np.maximum(tot - (c * (self.X[m].T @ R)).sum(axis=0), 1e-300)
            V[m] = self.df * np.maximum(1.0 - rss_z / rss, 0.0)
            coef[m] = c
        return (V, coef) if return_coef else V

    # ------------------------------------------------------------------
    def mode(self, V):
        return np.argmin(V, axis=0)

    def deviance(self, V):
        """Delta V = V - min V, which approximates the profile deviance of the shape."""
        return V - V.min(axis=0, keepdims=True)

    def membership(self, V, calibration="likelihood"):
        """Data-driven membership degrees of every candidate.

        'likelihood': mu = exp(-Delta V / 2), an approximation of the relative
                      profile likelihood (same ordering and same mode).
        'wilks'     : mu = P(chi2_d > Delta V); the alpha-cut of this
                      membership is the (1-alpha) asymptotic confidence region
                      of the shape parameter.
        """
        dV = self.deviance(V)
        if calibration == "likelihood":
            return np.exp(-0.5 * dV)
        if calibration == "wilks":
            return stats.chi2.sf(dV, df=self.d)
        raise ValueError(calibration)

    def cut_level(self, alpha, calibration="likelihood"):
        """Deviance level c_alpha defining the alpha-cut on the deviance scale."""
        if calibration == "likelihood":
            return 2.0 * np.log(1.0 / alpha)
        return stats.chi2.ppf(1.0 - alpha, df=self.d)

    def adequacy_threshold(self, level=0.99):
        return float(stats.chi2.ppf(level, df=self.r_dof))

    def inadequate(self, V, level=0.99):
        """Voxels whose best candidate is rejected by the adequacy test."""
        return V.min(axis=0) > self.adequacy_threshold(level)

    def statistic_at(self, Y, h):
        """LM statistic of an arbitrary HRF h (n_h,) for every voxel of Y."""
        R = self.project(Y)
        X = np.column_stack([S @ h for S in self.S])
        P = pinv(X)
        E = R - X @ (P @ R)
        if self.form == "regression":
            rss = np.maximum((E ** 2).sum(axis=0), 1e-300)
            return self.df * np.maximum(1.0 - self._rss_z(R) / rss, 0.0)
        s2 = (E ** 2).sum(axis=0) / self.df
        MZ = self.Zp - X @ (P @ self.Zp)
        u = MZ.T @ R
        return (u * (pinv(MZ.T @ MZ, rcond=1e-10) @ u)).sum(axis=0) / s2
