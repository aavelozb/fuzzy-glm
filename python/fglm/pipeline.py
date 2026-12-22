# -*- coding: utf-8 -*-
"""Whole-brain fuzzy GLM.

fuzzy_glm() runs Algorithm 1 of the paper on a matrix of voxel time series.
analyze() adds the design, the permutation thresholds and the classification
of the canonical detections, for a single run.

The defaults are those of the real-data analyses of the paper: stimulus and
HRF sampled every TR/16 and read at the middle of each volume, two-gamma
candidates peaking from 2 to 10 s every 0.5 s with dispersions 0.8, 1 and
1.2 (51 shapes), and 14 Laguerre functions with weight t^2 exp(-t).
"""
import numpy as np
from numpy.linalg import pinv
from scipy import stats

from .afglm import AlphaFGLM
from .design import event_conv_matrix, microtime_conv_matrix
from .hrf import candidate_family, gamma_hrf
from .icut import icut_fit
from .lm import LMSweep
from .noise import ar1_coefficient, ar1_whitener

# Settings of the paper
DEFAULT_TTP = np.arange(2.0, 10.0 + 1e-9, 0.5)
DEFAULT_DISP = (0.8, 1.0, 1.2)
DEFAULT_ALPHAS = np.round(np.arange(0.1, 0.91, 0.1), 2)
DEFAULT_MICROTIME = 16
DEFAULT_LAGUERRE_A = 2.0


def block_whitener(run_lengths, rho):
    """AR(1) whitening matrix with one block per run."""
    T = int(sum(run_lengths))
    K = np.zeros((T, T))
    start = 0
    for n in run_lengths:
        K[start:start + n, start:start + n] = ar1_whitener(int(n), rho)
        start += n
    return K


def estimate_rho(Y, U_list, W, h, batch=20000):
    """AR(1) coefficient of the residuals of the fit with h, pooled by the median."""
    fg = AlphaFGLM(U_list, W, [1.0])
    X = np.column_stack([S @ h for S in fg.S])
    P = pinv(X)
    rho = []
    for start in range(0, Y.shape[1], batch):
        R = fg.project(Y[:, start:start + batch])
        rho.append(ar1_coefficient(R - X @ (P @ R))[1])
    return float(np.median(np.concatenate(rho)))


def candidate_stats(fg1, R, H, contrast):
    """Contrast estimate and t statistic of the GLM of every candidate shape.

    R is the projected (and whitened) data of fg1, an AlphaFGLM with a single
    level. Returns two arrays of shape (number of candidates, voxels).
    """
    c = np.asarray(contrast, float)
    rr = (R ** 2).sum(axis=0)
    C = np.stack([S.T @ R for S in fg1.S])
    amp = np.empty((H.shape[0], R.shape[1]))
    tval = np.empty_like(amp)
    for m, h in enumerate(H):
        A_inv = pinv(np.einsum('n,jknm,m->jk', h, fg1.G, h))
        b = np.einsum('n,jnv->jv', h, C)
        theta = A_inv @ b
        s2 = np.maximum(rr - (theta * b).sum(axis=0), 0.0) / fg1.df
        amp[m] = c @ theta
        tval[m] = amp[m] / np.sqrt(np.maximum(s2 * (c @ A_inv @ c), 1e-300))
    return amp, tval


def possibility(V, d, amp=None, calibration="wilks", sign_restrict=False):
    """Most possible shape and possibility degrees from the LM statistics V.

    With sign_restrict, only shapes with a positive contrast estimate keep a
    nonzero degree (Remark 1). A voxel where no shape has a positive estimate
    keeps its unrestricted distribution.
    """
    V = np.array(V, float, copy=True)
    if sign_restrict:
        allowed = amp > 0
        allowed[:, ~allowed.any(axis=0)] = True
        V[~allowed] = np.inf
    mode = np.argmin(V, axis=0)
    dV = V - V[mode, np.arange(V.shape[1])]
    if calibration == "wilks":
        mu = stats.chi2.sf(dV, df=d)
    elif calibration == "likelihood":
        mu = np.exp(-0.5 * dV)
    else:
        raise ValueError(f"unknown calibration {calibration!r}")
    mu[~np.isfinite(dV)] = 0.0
    return mode, mu


def nominal_threshold(df, p=1e-3):
    """One-sided Student threshold at level p."""
    return float(stats.t.isf(p, df))


def fuzzy_glm(Y, U_list, W, t_h, contrast, ttp_grid=DEFAULT_TTP, disp_grid=DEFAULT_DISP,
              alphas=DEFAULT_ALPHAS, cut_levels=(0.5,), threshold=None, q=14,
              laguerre_a=DEFAULT_LAGUERRE_A, calibration="wilks", sign_restrict=False, whiten=True,
              rho=None, run_lengths=None, adequacy_level=0.99, hrf_cuts=False, hrf_every=1,
              minimal=False, batch=20000):
    """Fuzzy GLM of every column of Y (scans x voxels).

    U_list has one convolution operator per condition (event_conv_matrix),
    W holds the nuisance regressors including the constant, t_h are the
    peristimulus times of the HRF samples and contrast weighs the conditions.
    threshold is the c of the necessity and possibility of activation (by
    default the nominal threshold at p = 0.001). minimal=True computes only
    the two statistics that permutation_null needs. With hrf_cuts, the cuts
    of the fuzzy HRF are returned at every hrf_every-th sample of t_h.
    """
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    T, n_vox = Y.shape
    t_h = np.asarray(t_h, float)
    c = np.asarray(contrast, float)
    H, G = candidate_family(t_h, np.asarray(ttp_grid, float), tuple(disp_grid))
    h_can = gamma_hrf(t_h, 5.0)

    K = None
    if whiten:
        if rho is None:
            rho = estimate_rho(Y, U_list, W, h_can, batch)
        K = block_whitener(run_lengths or [T], rho)
    sweep = LMSweep(U_list, W, H, G, t_h, q=q, a=laguerre_a, K=K)
    fg1 = AlphaFGLM(U_list, W, [1.0], K=K)
    if threshold is None:
        threshold = nominal_threshold(fg1.df)
    adequacy = sweep.adequacy_threshold(adequacy_level)

    hrf_samples = np.arange(0, len(t_h), hrf_every)
    out = {"t": np.empty(n_vox), "t_canonical": np.empty(n_vox)}
    if not minimal:
        for key in ("amp", "amp_canonical", "t_modal", "ttp_mode", "disp_mode",
                    "necessity", "possibility"):
            out[key] = np.empty(n_vox)
        out["mode"] = np.empty(n_vox, int)
        out["inadequate"] = np.empty(n_vox, bool)
        out["theta"] = np.empty((len(U_list), n_vox))
        for a in cut_levels:
            for key in ("tL", "tU", "ampL", "ampU"):
                out[f"{key}_{a:g}"] = np.empty(n_vox)
            if hrf_cuts:
                out[f"hrfL_{a:g}"] = np.empty((len(hrf_samples), n_vox))
                out[f"hrfU_{a:g}"] = np.empty((len(hrf_samples), n_vox))

    for start in range(0, n_vox, batch):
        sl = slice(start, min(n_vox, start + batch))
        Yb = Y[:, sl]
        R = fg1.project(Yb)
        V = sweep.sweep(Yb)
        amp, tval = candidate_stats(fg1, R, H, c)
        amp_can, t_can = candidate_stats(fg1, R, h_can[None], c)
        mode, mu = possibility(V, sweep.d, amp, calibration, sign_restrict)
        fit = icut_fit(fg1, Yb, H, mu, alphas, c, omega=0.0, batch=batch)
        out["t"][sl] = fit["t"]
        out["t_canonical"][sl] = t_can[0]
        if minimal:
            continue

        vox = np.arange(R.shape[1])
        out["theta"][:, sl] = fit["theta"]
        out["amp"][sl] = c @ fit["theta"]
        out["amp_canonical"][sl] = amp_can[0]
        out["t_modal"][sl] = tval[mode, vox]
        out["mode"][sl] = mode
        out["ttp_mode"][sl] = G[mode, 0]
        out["disp_mode"][sl] = G[mode, 1] if G.shape[1] > 1 else disp_grid[0]
        out["inadequate"][sl] = V[mode, vox] > adequacy

        above = tval > threshold
        out["possibility"][sl] = np.where(above, mu, 0.0).max(axis=0)
        out["necessity"][sl] = 1.0 - np.where(above, 0.0, mu).max(axis=0)

        for a in cut_levels:
            in_cut = mu >= a
            in_cut[mode, vox] = True          # the cut is never empty
            out[f"tL_{a:g}"][sl] = np.where(in_cut, tval, np.inf).min(axis=0)
            out[f"tU_{a:g}"][sl] = np.where(in_cut, tval, -np.inf).max(axis=0)
            out[f"ampL_{a:g}"][sl] = np.where(in_cut, amp, np.inf).min(axis=0)
            out[f"ampU_{a:g}"][sl] = np.where(in_cut, amp, -np.inf).max(axis=0)
            if hrf_cuts:
                for i, n in enumerate(hrf_samples):
                    h_n = H[:, n:n + 1]
                    out[f"hrfL_{a:g}"][i, sl] = np.where(in_cut, h_n, np.inf).min(axis=0)
                    out[f"hrfU_{a:g}"][i, sl] = np.where(in_cut, h_n, -np.inf).max(axis=0)

    out.update(df=fg1.df, rho=rho, threshold=float(threshold), H=H, gamma=G, t_h=t_h,
               t_hrf=t_h[hrf_samples], adequacy_threshold=adequacy, n_candidates=H.shape[0],
               off_span=float(sweep.off_span.max()))
    return out


def classify(t_canonical, tL, tU, c):
    """Labels of the canonical detections at threshold c.

    1 shape-robust, 2 shape-sensitive, 3 possible omission, 0 otherwise.
    """
    detected = t_canonical > c
    labels = np.zeros(len(t_canonical), np.int8)
    labels[detected & (tL > c)] = 1
    labels[detected & (tL <= c)] = 2
    labels[~detected & (tU > c)] = 3
    return labels


def hrf_grid(TR, len_h=32.0, microtime=DEFAULT_MICROTIME):
    """Peristimulus times of the HRF samples: every TR/microtime, or every TR if microtime is None."""
    dt = TR if not microtime else TR / microtime
    return np.arange(int(round(len_h / dt)) + 1) * dt


def build_design(events, TR, T, t_h, slice_ref=0.5, microtime=DEFAULT_MICROTIME):
    """One convolution operator per condition; events holds (onsets, durations) pairs in seconds.

    With microtime=None, the operator of earlier versions of the paper (HRF
    sampled every TR, event_conv_matrix) is used.
    """
    U_list = []
    for onsets, durations in events:
        onsets = np.asarray(onsets, float)
        durations = np.asarray(durations, float)
        if microtime:
            U = microtime_conv_matrix(onsets, durations, TR, T, len(t_h), t_h[1] - t_h[0],
                                      offset=slice_ref * TR)
        else:
            U = event_conv_matrix(onsets, durations, TR, T, len(t_h), offset=slice_ref * TR)
        U_list.append(U)
    return U_list


def permutation_null(Y, events, TR, W, contrast, n_perm=20, seed=20240909, rho=None,
                     len_h=32.0, microtime=DEFAULT_MICROTIME, slice_ref=0.5, **kwargs):
    """Statistics of the method and of the canonical GLM under permuted trial labels.

    events is a list with one (onsets, durations) pair per condition. The
    whole procedure is rerun on every permuted design, keeping the AR(1)
    coefficient of the observed one. Returns two arrays (n_perm x voxels).
    """
    T = Y.shape[0]
    t_h = hrf_grid(TR, len_h, microtime)
    onsets = np.concatenate([np.asarray(e[0], float) for e in events])
    durations = np.concatenate([np.asarray(e[1], float) for e in events])
    labels = np.concatenate([np.full(len(e[0]), i) for i, e in enumerate(events)])
    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, Y.shape[1]), np.float32)
    null_canonical = np.empty_like(null)
    for b in range(n_perm):
        perm = rng.permutation(labels)
        permuted = [(onsets[perm == i], durations[perm == i]) for i in range(len(events))]
        U_perm = build_design(permuted, TR, T, t_h, slice_ref, microtime)
        res = fuzzy_glm(Y, U_perm, W, t_h, contrast, rho=rho, minimal=True, **kwargs)
        null[b] = res["t"]
        null_canonical[b] = res["t_canonical"]
    return null, null_canonical


def analyze(Y, events, TR, W, contrast, len_h=32.0, microtime=DEFAULT_MICROTIME, n_perm=20,
            seed=20240909, p_voxel=1e-3, cut_levels=(0.5,), slice_ref=0.5, hrf_step=1.0,
            **kwargs):
    """Complete analysis of one run.

    With n_perm > 0, the thresholds of the method and of the canonical GLM
    are the (1 - p_voxel) quantiles of their permutation nulls; otherwise
    both are the nominal Student threshold. The canonical threshold is the
    one used for necessity, possibility and the classification. The cuts of
    the fuzzy HRF (hrf_cuts=True) are returned about every hrf_step seconds.
    """
    T = Y.shape[0]
    t_h = hrf_grid(TR, len_h, microtime)
    U_list = build_design(events, TR, T, t_h, slice_ref, microtime)
    kwargs.setdefault("hrf_every", max(1, int(round(hrf_step / (t_h[1] - t_h[0])))))
    whiten = kwargs.pop("whiten", True)
    rho = kwargs.pop("rho", None)
    if whiten and rho is None:
        rho = estimate_rho(Y, U_list, W, gamma_hrf(t_h, 5.0))

    df = AlphaFGLM(U_list, W, [1.0]).df
    thr_method = thr_canonical = nominal_threshold(df, p_voxel)
    null = null_canonical = None
    if n_perm > 0:
        null, null_canonical = permutation_null(Y, events, TR, W, contrast, n_perm, seed, rho=rho,
                                                len_h=len_h, microtime=microtime,
                                                slice_ref=slice_ref, whiten=whiten, **kwargs)
        thr_method = float(np.quantile(null.astype(float), 1 - p_voxel))
        thr_canonical = float(np.quantile(null_canonical.astype(float), 1 - p_voxel))

    out = fuzzy_glm(Y, U_list, W, t_h, contrast, threshold=thr_canonical, rho=rho,
                    whiten=whiten, cut_levels=cut_levels, **kwargs)
    out.update(threshold_method=thr_method, threshold_canonical=thr_canonical, n_perm=n_perm,
               null=null, null_canonical=null_canonical, U_list=U_list)
    for a in cut_levels:
        out[f"class_{a:g}"] = classify(out["t_canonical"], out[f"tL_{a:g}"], out[f"tU_{a:g}"],
                                       thr_canonical)
    return out
