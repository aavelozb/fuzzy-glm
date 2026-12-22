# -*- coding: utf-8 -*-
"""Synthetic event-related design shared by all simulation experiments."""
import numpy as np

from .design import toeplitz_conv, legendre_drift
from .hrf import gamma_hrf
from .noise import ar_simulate


class SimDesign:
    """T scans at TR seconds, impulse events with ISI uniform on [8,14] scans
    (16-28 s), Legendre drift of order 3 with random coefficients, unit
    noise variance. The event train is fixed (seed_events) so that all
    experiments share the same design; noise and drift use the caller's rng.
    """

    def __init__(self, T=240, TR=2.0, len_h=32.0, seed_events=7, drift_order=3,
                 drift_sd=(2.0, 1.0, 0.7, 0.5)):
        self.T, self.TR = T, TR
        self.t_h = np.arange(0.0, len_h + TR, TR)
        self.n_h = len(self.t_h)
        stim = np.zeros(T)
        t_ev, rng = 5, np.random.default_rng(seed_events)
        while t_ev <= T - int(np.ceil(len_h / TR)):
            stim[t_ev] = 1.0
            t_ev += rng.integers(8, 15)
        self.stim = stim
        self.n_events = int(stim.sum())
        self.U = toeplitz_conv(stim, self.n_h)
        self.W = legendre_drift(T, drift_order)
        self.drift_sd = np.asarray(drift_sd[:drift_order + 1], float)
        self.t = np.arange(T) * TR

    def signal(self, h):
        return self.U @ h

    def amplitude_for_snr(self, h, snr):
        """theta such that std(theta * U h) = snr (noise variance one)."""
        s = self.signal(h)
        return float(snr / s.std())

    def simulate(self, h_true, snr, rng, n=1, rho=0.0):
        """Returns Y (T x n) and the true amplitude theta (peak units)."""
        theta = self.amplitude_for_snr(h_true, snr)
        clean = theta * self.signal(h_true)
        drift = self.W @ rng.normal(0.0, self.drift_sd[:, None] * np.ones((1, n)))
        if rho > 0:
            noise = ar_simulate(self.T, rho, 1.0, rng, n)
        else:
            noise = rng.normal(0.0, 1.0, (self.T, n))
        return clean[:, None] + drift + noise, theta

    def simulate_null(self, rng, n=1, rho=0.0):
        drift = self.W @ rng.normal(0.0, self.drift_sd[:, None] * np.ones((1, n)))
        noise = ar_simulate(self.T, rho, 1.0, rng, n) if rho > 0 \
            else rng.normal(0.0, 1.0, (self.T, n))
        return drift + noise

    def canonical(self):
        return gamma_hrf(self.t_h, 5.0)

    def plateau_truth(self, a=3.5, b=9.5):
        h = 0.5 * gamma_hrf(self.t_h, a) + 0.5 * gamma_hrf(self.t_h, b)
        return h / h.max()
