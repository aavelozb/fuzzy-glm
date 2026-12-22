# -*- coding: utf-8 -*-
"""Design construction: convolution operators, nuisance bases, projectors."""
import numpy as np
from numpy.linalg import pinv


def toeplitz_conv(u, n_h):
    """Toeplitz matrix U (T x n_h) such that U @ h == np.convolve(u, h)[:T]."""
    T = len(u)
    U = np.zeros((T, n_h))
    for k in range(n_h):
        U[k:, k] = u[:T - k]
    return U


def event_conv_matrix(onsets, durations, TR, T, n_h, dt=0.1, offset=None):
    """Convolution operator for events with arbitrary onsets and durations.

    The HRF h is sampled every TR seconds (n_h samples) and linearly
    interpolated between samples. The predicted signal at scan times
    t_n = n*TR + offset is s(t_n) = sum_k h_k (u * Lambda_k)(t_n), where u is
    the stimulus on a fine grid (step dt), a box-car of unit area per event
    so that a brief event evokes exactly h, and Lambda_k is the hat function
    centered at k*TR. Column k of the returned matrix U (T x n_h)
    is (u * Lambda_k) sampled at the scan times, so that U @ h is the
    expected response. offset defaults to TR/2 (slice-timing reference).
    """
    if offset is None:
        offset = TR / 2.0
    n_fine = int(np.ceil((T * TR + n_h * TR) / dt)) + 1
    u = np.zeros(n_fine)
    for on, du in zip(onsets, durations):
        i0 = int(round(on / dt))
        i1 = max(i0 + 1, int(round((on + max(du, dt)) / dt)))
        u[i0:i1] = 1.0 / ((i1 - i0) * dt)          # every event integrates to one
    tf = np.arange(n_fine) * dt
    hat = np.maximum(0.0, 1.0 - np.abs(tf[tf <= 2 * TR] - TR) / TR)  # hat centred at TR
    base = np.convolve(u, hat)[:n_fine] * dt        # (u * Lambda_0) shifted by TR
    scan_t = np.arange(T) * TR + offset
    U = np.zeros((T, n_h))
    for k in range(n_h):
        # Lambda_k is centred at k*TR: shift base (centred at TR) by (k-1)*TR
        shift = int(round((k - 1) * TR / dt))
        col = np.zeros(n_fine)
        if shift >= 0:
            col[shift:] = base[:n_fine - shift]
        else:
            col[:n_fine + shift] = base[-shift:]
        U[:, k] = np.interp(scan_t, tf, col)
    return U


def microtime_conv_matrix(onsets, durations, TR, T, n_h, dt, offset=None):
    """Convolution operator with the HRF sampled every dt seconds (microtime).

    Same model as event_conv_matrix: every event is a box-car of unit area,
    the HRF is linearly interpolated between its samples and the scans are
    read at n*TR + offset (default TR/2). Here the HRF is sampled every dt
    (TR/16 in the paper) and the integral of each box-car against the hat
    functions is computed exactly.
    """
    scan_t = np.arange(T) * TR + (TR / 2.0 if offset is None else offset)
    lags = np.arange(n_h) * dt

    def hat_integral(x):
        """Integral of the hat function of half-width dt centred at 0, from -inf to x."""
        z = np.clip(x / dt, -1.0, 1.0)
        return dt * np.where(z < 0, 0.5 * (1 + z) ** 2, 1.0 - 0.5 * (1 - z) ** 2)

    U = np.zeros((T, n_h))
    for on, du in zip(onsets, durations):
        width = max(du, dt)
        a = scan_t[:, None] - on - lags[None]
        U += (hat_integral(a) - hat_integral(a - width)) / width
    return U


def legendre_drift(T, order=3):
    """Legendre polynomials of degree 0..order on [-1, 1] (T x (order+1))."""
    x = np.linspace(-1, 1, T)
    return np.column_stack([np.polynomial.legendre.Legendre.basis(d)(x)
                            for d in range(order + 1)])


def dct_highpass(T, TR, cutoff=128.0):
    """Constant plus discrete cosine set below the cutoff period (SPM style)."""
    n = np.arange(T)
    K = int(np.floor(2 * T * TR / cutoff))
    cols = [np.ones(T) / np.sqrt(T)]
    for k in range(1, K + 1):
        cols.append(np.sqrt(2.0 / T) * np.cos(np.pi * (2 * n + 1) * k / (2 * T)))
    return np.column_stack(cols)


def residual_projector(W):
    """M_W = I - W W^+ (orthogonal projector onto the nuisance complement)."""
    return np.eye(W.shape[0]) - W @ pinv(W)
