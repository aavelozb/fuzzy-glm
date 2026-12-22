# -*- coding: utf-8 -*-
"""Serial correlation: AR(1) estimation and whitening."""
import numpy as np


def ar1_coefficient(E):
    """Lag-one autocorrelation of residual columns E (T x V), pooled by median."""
    E = np.atleast_2d(E.T).T
    E = E - E.mean(axis=0)
    num = (E[1:] * E[:-1]).sum(axis=0)
    den = (E ** 2).sum(axis=0)
    rho = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    return float(np.median(rho)), rho


def ar1_whitener(T, rho):
    """Matrix K such that K e is white when e is AR(1) with coefficient rho."""
    K = np.eye(T)
    for t in range(1, T):
        K[t, t - 1] = -rho
    K[0, 0] = np.sqrt(1.0 - rho ** 2)
    return K


def ar_simulate(T, rho, sigma, rng, n=1):
    """AR(1) noise with stationary variance sigma^2 (T x n)."""
    e = rng.normal(0.0, sigma * np.sqrt(1 - rho ** 2), (T, n))
    x = np.zeros((T, n))
    x[0] = rng.normal(0.0, sigma, n)
    for t in range(1, T):
        x[t] = rho * x[t - 1] + e[t]
    return x
