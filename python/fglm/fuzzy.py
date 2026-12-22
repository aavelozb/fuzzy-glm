# -*- coding: utf-8 -*-
"""From membership degrees on the candidate family to the fuzzy HRF.

The bridge is Zadeh's extension principle applied to the coordinate maps
gamma -> h_gamma(t): the alpha-cut of the fuzzy number h~(t) is the interval
[min_{gamma in Gamma_alpha} h_gamma(t), max_{gamma in Gamma_alpha} h_gamma(t)].
"""
import numpy as np

from .hrf import gamma_hrf, candidate_family, time_to_peak, fwhm


def alpha_cuts(mu, H, alphas, batch=20000):
    """Alpha-cut bounds of the fuzzy HRF for every voxel.

    mu: (M x V) memberships, H: (M x n_h) candidates, alphas: (n_alpha,).
    Returns hL, hU of shape (n_alpha, n_h, V). The mode (argmax mu) always
    belongs to every cut, so cuts are never empty.
    """
    mu = np.atleast_2d(mu)
    M, V = mu.shape
    n_h = H.shape[1]
    alphas = np.asarray(alphas, float)
    hL = np.empty((len(alphas), n_h, V))
    hU = np.empty((len(alphas), n_h, V))
    for b0 in range(0, V, batch):
        sl = slice(b0, min(V, b0 + batch))
        mb = mu[:, sl]                                    # M x B
        best = np.argmax(mb, axis=0)
        for i, a in enumerate(alphas):
            sel = (mb >= a)                               # M x B
            sel[best, np.arange(sel.shape[1])] = True
            selT = sel.T[:, :, None]                      # B x M x 1
            hL[i, :, sl] = np.where(selT, H[None], np.inf).min(axis=1).T
            hU[i, :, sl] = np.where(selT, H[None], -np.inf).max(axis=1).T
    return hL, hU


def lr_summary(hL, hU, mode, alpha0=0.05):
    """Triangular LR number <zeta(t), a(t), eta(t)> matching the cut at alpha0."""
    zeta = (mode - hL) / (1.0 - alpha0)
    eta = (hU - mode) / (1.0 - alpha0)
    return zeta, mode, eta


def membership_from_cuts(z, hL_t, hU_t, alphas):
    """Membership function of h~(t) at values z, from its nested alpha-cuts.

    mu(z) = max{alpha : hL_t(alpha) <= z <= hU_t(alpha)} (0 outside the
    widest cut). hL_t, hU_t have shape (n_alpha,).
    """
    z = np.asarray(z, float)
    mu = np.zeros_like(z)
    for a, lo, up in zip(alphas, hL_t, hU_t):
        inside = (z >= lo - 1e-12) & (z <= up + 1e-12)
        mu[inside] = np.maximum(mu[inside], a)
    return mu


def expert_fuzzy_hrf(t_h, alphas, ttp_range=(4.0, 8.0), fwhm_range=(2.0, 5.0),
                     alpha0=0.5, ttp_grid=None, disp_grid=None):
    """Fixed, expert-specified fuzzy HRF of Veloz et al. (2020).

    A family of two-gamma shapes is generated on a (time-to-peak, dispersion)
    grid; the members whose time-to-peak and FWHM fall in the prescribed
    ranges define the alpha0-cut through their pointwise envelope, and
    triangular membership functions with the canonical HRF as mode complete
    the fuzzy number at every instant. Returns hL, hU of shape (n_alpha, n_h).
    """
    if ttp_grid is None:
        ttp_grid = np.arange(2.0, 10.01, 0.25)
    if disp_grid is None:
        disp_grid = np.arange(0.6, 1.61, 0.1)
    tf = np.arange(0, t_h[-1] + 0.05, 0.05)
    Hf, G = candidate_family(tf, ttp_grid, disp_grid)
    keep = []
    for h, g in zip(Hf, G):
        p, w = time_to_peak(tf, h), fwhm(tf, h)
        if ttp_range[0] <= p <= ttp_range[1] and fwhm_range[0] <= w <= fwhm_range[1]:
            keep.append(gamma_hrf(t_h, g[0], g[1]))
    keep.append(gamma_hrf(t_h, 5.0))                 # canonical member
    keep = np.array(keep)
    lo0, up0 = keep.min(axis=0), keep.max(axis=0)
    b = gamma_hrf(t_h, 5.0)
    a = (-alpha0 * b + lo0) / (1.0 - alpha0)         # left support
    c = (-alpha0 * b + up0) / (1.0 - alpha0)         # right support
    hL = np.array([b - (b - a) * (1.0 - al) for al in alphas])
    hU = np.array([b + (c - b) * (1.0 - al) for al in alphas])
    return hL, hU
