# -*- coding: utf-8 -*-
"""Hemodynamic response function families and flexible bases.

All HRFs are returned peak-normalized (maximum equal to one) so that the
amplitude parameter of the GLM is expressed in signal units at the peak.
"""
import numpy as np
from scipy import special


def gamma_hrf(t, ttp=5.0, disp=1.0, ratio=1.0 / 6.0, under_delay=10.0):
    """Two-gamma HRF indexed by its time-to-peak and a dispersion factor.

    h(t) = g(t; ttp/disp, disp) - ratio * g(t; (ttp+under_delay)/disp, disp)
    with g(t; a, b) the gamma density kernel t^a exp(-t/b) (mode a*b).
    disp = 1 reproduces the family used in the previous drafts, whose
    canonical member has ttp = 5 s.
    """
    t = np.asarray(t, dtype=float)
    a1, a2 = ttp / disp, (ttp + under_delay) / disp
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = np.exp(a1 * np.log(np.maximum(t, 1e-12)) - t / disp
                    - special.gammaln(a1 + 1) - (a1 + 1) * np.log(disp))
        g2 = np.exp(a2 * np.log(np.maximum(t, 1e-12)) - t / disp
                    - special.gammaln(a2 + 1) - (a2 + 1) * np.log(disp))
    h = g1 - ratio * g2
    h[t <= 0] = 0.0
    m = h.max()
    return h / m if m > 0 else h


def glover_hrf(t, tau1=5.4, tau2=10.8, delta1=6.0, delta2=12.0, c=0.35):
    """Double gamma-variate formula of Glover (1999), peak-normalized."""
    t = np.asarray(t, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = ((t / tau1) ** delta1 * np.exp(-delta1 / tau1 * (t - tau1))
             - c * (t / tau2) ** delta2 * np.exp(-delta2 / tau2 * (t - tau2)))
    h[t <= 0] = 0.0
    return h / h.max()


def canonical_hrf(t):
    """Canonical member of the two-gamma family (time-to-peak 5 s)."""
    return gamma_hrf(t, 5.0)


def time_to_peak(t, h):
    return float(t[int(np.argmax(h))])


def fwhm(t, h):
    """Full width at half maximum of the positive lobe (seconds)."""
    half = 0.5 * h.max()
    above = np.where(h >= half)[0]
    return float(t[above[-1]] - t[above[0]]) if len(above) else 0.0


def laguerre_basis(t, q=14, a=5.0):
    """Weighted Laguerre functions g_j(t) = L_j^{(a)}(t) t^a e^{-t}, j < q."""
    t = np.asarray(t, dtype=float)
    w = t ** a * np.exp(-t)
    return np.column_stack([special.genlaguerre(j, a)(t) * w for j in range(q)])


def fir_basis(n_h, q):
    """FIR basis: q unit impulses (bins) on the first q HRF samples."""
    B = np.zeros((n_h, q))
    for j in range(q):
        B[j, j] = 1.0
    return B


def candidate_family(t, ttp_grid, disp_grid=(1.0,)):
    """Grid of two-gamma candidates.

    Returns H (M x n_h) and gamma (M x d) with d = 1 if a single dispersion
    is given, d = 2 otherwise. The grid is ordered ttp-major.
    """
    H, G = [], []
    for d in disp_grid:
        for p in ttp_grid:
            H.append(gamma_hrf(t, p, d))
            G.append([p] if len(disp_grid) == 1 else [p, d])
    return np.array(H), np.array(G)


def informed_basis(t, TR):
    """Canonical HRF with its temporal and dispersion derivatives (3 x n_h)."""
    h0 = gamma_hrf(t, 5.0)
    dt = (gamma_hrf(t + 0.5, 5.0) - gamma_hrf(t - 0.5, 5.0))  # temporal derivative
    dd = (gamma_hrf(t, 5.0, 1.05) - gamma_hrf(t, 5.0, 0.95)) / 0.1
    return np.vstack([h0, dt / np.abs(dt).max(), dd / np.abs(dd).max()])
