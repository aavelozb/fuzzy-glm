# -*- coding: utf-8 -*-
"""Interval-valued HRF: band-constrained fit, KKT multipliers, envelopes.

Single-voxel routines (loops over small convex programs solved by SLSQP).
The band [hL0, hU0] is the support of the possibility distribution; the
mode is the band-constrained penalized least-squares estimate; memberships
are relative profile likelihoods; alpha-cuts are extremal envelopes.
"""
import numpy as np
from numpy.linalg import pinv
from scipy import optimize

from .design import residual_projector
from .hrf import laguerre_basis


class BandHRF:
    def __init__(self, U, W, hL0, hU0, t_h, lam_s=5.0, q=14, a=5.0, K=None):
        U, W = np.asarray(U, float), np.asarray(W, float)
        self.K = None if K is None else np.asarray(K, float)
        if self.K is not None:
            U, W = self.K @ U, self.K @ W
        self.T, self.n_h = U.shape
        self.MW = residual_projector(W)
        self.S = self.MW @ U
        self.k_w = np.linalg.matrix_rank(W)
        self.hL0, self.hU0 = np.asarray(hL0, float), np.asarray(hU0, float)
        self.hmid = 0.5 * (self.hL0 + self.hU0)
        D2 = np.diff(np.eye(self.n_h), 2, axis=0)
        self.lam_s = lam_s
        self.Pen = lam_s * (D2.T @ D2)
        self.StS = self.S.T @ self.S
        self.Gpen = self.StS + self.Pen
        self.Zp = self.S @ laguerre_basis(t_h, q, a)
        self.kdof = self.k_w + 1
        self._JL = np.hstack([np.eye(self.n_h), -self.hL0[:, None]])
        self._JU = np.hstack([-np.eye(self.n_h), self.hU0[:, None]])

    def project(self, y):
        y = np.asarray(y, float)
        if self.K is not None:
            y = self.K @ y
        return self.MW @ y

    # ---------------------------------------------------------------- fit
    def fit(self, y, h_init=None, normalize_peak=True):
        """Band-constrained penalized ML fit in the pair (beta, theta).

        The objective depends on beta only, so the scale of h = beta/theta is
        not identified by the likelihood (bilinearity of theta h). With
        normalize_peak=True a second pass adds the linear equality
        beta(t*) = theta, i.e. h(t*) = 1 at the peak instant t* of the first
        pass, which identifies theta as the peak amplitude in signal units
        and keeps the program convex.
        """
        r = self.project(y)
        Str = self.S.T @ r
        n = self.n_h
        f = lambda z: float(z[:n] @ self.Gpen @ z[:n] - 2 * Str @ z[:n])
        jac = lambda z: np.concatenate([2 * (self.Gpen @ z[:n] - Str), [0.0]])
        cons = [
            {'type': 'ineq', 'fun': lambda z: z[:n] - z[n] * self.hL0, 'jac': lambda z: self._JL},
            {'type': 'ineq', 'fun': lambda z: z[n] * self.hU0 - z[:n], 'jac': lambda z: self._JU},
            {'type': 'ineq', 'fun': lambda z: np.array([z[n]]),
             'jac': lambda z: np.concatenate([np.zeros(n), [1.0]])[None, :]},
        ]
        h0 = self.hmid if h_init is None else np.asarray(h_init, float)
        x0 = self.S @ h0
        th0 = max(float(r @ x0 / max(x0 @ x0, 1e-12)), 0.05)
        z0 = np.concatenate([np.clip(th0 * h0, th0 * self.hL0, th0 * self.hU0), [th0]])
        res = optimize.minimize(f, z0, jac=jac, constraints=cons, method='SLSQP',
                                options={'maxiter': 400, 'ftol': 1e-11})
        t_star = None
        if normalize_peak:
            t_star = int(np.argmax(res.x[:n]))
            e = np.zeros(n + 1); e[t_star] = 1.0; e[n] = -1.0
            cons_eq = cons + [{'type': 'eq', 'fun': lambda z, e=e: np.array([e @ z]),
                               'jac': lambda z, e=e: e[None, :]}]
            res = optimize.minimize(f, res.x, jac=jac, constraints=cons_eq, method='SLSQP',
                                    options={'maxiter': 400, 'ftol': 1e-11})
        beta, theta = res.x[:n], res.x[n]
        h = beta / theta if theta > 1e-8 else self.hmid.copy()
        g = 2 * (self.Gpen @ beta - Str)
        act_L = beta - theta * self.hL0 < 1e-5
        act_U = theta * self.hU0 - beta < 1e-5
        lamL = np.where(act_L, np.maximum(g, 0.0), 0.0)
        lamU = np.where(act_U, np.maximum(-g, 0.0), 0.0)
        return dict(h=h, theta=theta, beta=beta, grad=g, lamL=lamL, lamU=lamU,
                    active_L=act_L, active_U=act_U, success=res.success, t_star=t_star)

    def peak_scale(self, h):
        """Rescale h to peak one while keeping it inside the band."""
        cs = [self.hU0[t] / h[t] for t in range(self.n_h) if h[t] > 1e-9]
        cs += [self.hL0[t] / h[t] for t in range(self.n_h) if h[t] < -1e-9]
        cmax = min(cs) if cs else 1.0
        cpk = 1.0 / h.max() if h.max() > 0 else 1.0
        return h * min(cmax, cpk)

    # ------------------------------------------------------- memberships
    def profile_rss(self, r, h):
        num = max(float(r @ (self.S @ h)), 0.0) ** 2
        den = float(h @ self.Gpen @ h)
        return float(r @ r) - (num / den if den > 1e-12 else 0.0)

    def deviance(self, y, h_hat, H):
        """Profile deviance of the trajectories H (n x n_h) relative to h_hat."""
        r = self.project(y)
        rss0 = self.profile_rss(r, h_hat)
        s2 = rss0 / (self.T - self.kdof)
        return np.array([(self.profile_rss(r, h) - rss0) / s2 for h in np.atleast_2d(H)])

    def membership(self, y, h_hat, H):
        return np.exp(-0.5 * np.maximum(self.deviance(y, h_hat, H), 0.0))

    def envelopes(self, y, h_hat, alphas, cut_level=None, t_star=None):
        """Extremal alpha-cut envelopes (n_alpha x n_h each) by convex programs.

        Because the membership is scale invariant, the trajectories are
        normalized by the linear equality h(t_star) = 1 (t_star = peak instant
        of h_hat by default), so that the envelopes describe the shape at a
        common scale; at t_star the fuzzy number is crisp.
        """
        r = self.project(y)
        rss0 = self.profile_rss(r, h_hat)
        s2 = rss0 / (self.T - self.kdof)
        a_vec = self.S.T @ r
        bounds = list(zip(self.hL0, self.hU0))
        if t_star is None:
            t_star = int(np.argmax(h_hat))
        e_star = np.zeros(self.n_h); e_star[t_star] = 1.0
        norm_c = {'type': 'eq', 'fun': lambda h: np.array([h[t_star] - 1.0]),
                  'jac': lambda h: e_star[None, :]}
        h_ref = h_hat / h_hat[t_star]
        hL, hU = [], []
        for al in alphas:
            c_al = 2.0 * np.log(1.0 / al) if cut_level is None else cut_level(al)
            Q = float(r @ r) - (rss0 + c_al * s2)
            lo, up = np.empty(self.n_h), np.empty(self.n_h)
            cons = [norm_c]
            if Q > 0:
                def c_fun(h):
                    Gh2 = max(float(h @ self.Gpen @ h), 1e-12)
                    ah = float(a_vec @ h)
                    return ah * ah / Gh2 - Q

                def c_jac(h):
                    Gh2 = max(float(h @ self.Gpen @ h), 1e-12)
                    ah = float(a_vec @ h)
                    return 2 * ah * a_vec / Gh2 - 2 * ah * ah * (self.Gpen @ h) / Gh2 ** 2
                cons += [{'type': 'ineq', 'fun': c_fun, 'jac': c_jac},
                         {'type': 'ineq', 'fun': lambda h: float(a_vec @ h), 'jac': lambda h: a_vec}]
            for t_i in range(self.n_h):
                if t_i == t_star:
                    lo[t_i] = up[t_i] = 1.0
                    continue
                for sgn, out in ((1.0, lo), (-1.0, up)):
                    e = np.zeros(self.n_h); e[t_i] = sgn
                    res = optimize.minimize(lambda h, e=e: float(e @ h), h_ref,
                                            jac=lambda h, e=e: e, bounds=bounds,
                                            constraints=cons, method='SLSQP',
                                            options={'maxiter': 200, 'ftol': 1e-9})
                    out[t_i] = res.fun if sgn > 0 else -res.fun
            hL.append(lo); hU.append(up)
        return np.array(hL), np.array(hU)

    # ---------------------------------------------------------- adequacy
    def lm_statistic(self, y, h):
        """LM adequacy statistic of Cassidy et al. at the trajectory h."""
        r = self.project(y)
        x = self.S @ h
        P = x / max(x @ x, 1e-12)
        e = r - x * (P @ r)
        s2 = (e @ e) / (self.T - self.kdof)
        MZ = self.Zp - np.outer(x, P @ self.Zp)
        u = MZ.T @ r
        return float(u @ pinv(MZ.T @ MZ, rcond=1e-10) @ u / s2)

    def adequacy_dof(self):
        x = self.S @ self.hmid
        MZ = self.Zp - np.outer(x, (x / (x @ x)) @ self.Zp)
        return int(np.linalg.matrix_rank(MZ.T @ MZ))
