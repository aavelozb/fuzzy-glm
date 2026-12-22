import numpy as np
import pytest

from fglm import (AlphaFGLM, LMSweep, analyze, candidate_family, candidate_stats, dct_highpass,
                  event_conv_matrix, fuzzy_glm, gamma_hrf, icut_fit, microtime_conv_matrix,
                  possibility)
from fglm.pipeline import DEFAULT_DISP, DEFAULT_TTP


def design(seed=0, T=200, TR=2.0):
    rng = np.random.default_rng(seed)
    on = np.sort(rng.choice(np.arange(10.0, T * TR - 40, 4.0), 60, replace=False))
    lab = rng.integers(0, 2, len(on))
    events = [(on[lab == k], np.zeros((lab == k).sum())) for k in range(2)]
    n_h = 17
    t_h = np.arange(n_h) * TR
    U = [event_conv_matrix(o, d, TR, T, n_h) for o, d in events]
    W = dct_highpass(T, TR, 128.0)
    return rng, events, U, W, t_h, TR, T


def test_sweep_mode_is_least_squares():
    rng, _, U, W, t_h, _, T = design()
    H, G = candidate_family(t_h, np.arange(3.0, 10.01, 0.5), (0.8, 1.0, 1.2))
    Y = rng.normal(size=(T, 300)) + np.outer(U[1] @ gamma_hrf(t_h, 7.0), np.ones(300))
    lm = LMSweep(U, W, H, G, t_h)
    V = lm.sweep(Y)
    fg = AlphaFGLM(U, W, [1.0])
    R = fg.project(Y)
    rss = np.array([((R - np.column_stack([S @ h for S in fg.S]) @ fg.crisp(Y, h)["theta"]) ** 2).sum(0)
                    for h in H])
    assert lm.off_span.max() < 1e-3
    assert (np.argmin(V, 0) == np.argmin(rss, 0)).mean() == 1.0


def test_icut_single_candidate_is_crisp_glm():
    rng, _, U, W, t_h, _, T = design(1)
    h = gamma_hrf(t_h, 6.0)
    Y = rng.normal(size=(T, 50))
    fg1 = AlphaFGLM(U, W, [1.0])
    c = np.array([-1.0, 1.0])
    t_ic = icut_fit(fg1, Y, h[None], np.ones((1, 50)), [0.5], c)["t"]
    f = fg1.crisp(Y, h)
    t_cr = AlphaFGLM.contrast_t(f["theta"], f["Sigma"], c)
    np.testing.assert_allclose(t_ic, t_cr, rtol=1e-8)
    amp, tt = candidate_stats(fg1, fg1.project(Y), h[None], c)
    np.testing.assert_allclose(tt[0], t_cr, rtol=1e-8)


def test_wilks_cut_coverage():
    """The cut at alpha contains the true shape in about 1 - alpha of the voxels."""
    rng, _, U, W, t_h, _, T = design(2)
    H, G = candidate_family(t_h, np.arange(3.0, 10.01, 0.25))
    k0 = int(np.argmin(np.abs(G[:, 0] - 7.0)))
    Y = rng.normal(size=(T, 2000)) + np.outer(U[1] @ H[k0] * 1.5 + U[0] @ H[k0], np.ones(2000))
    lm = LMSweep(U, W, H, G, t_h)
    _, mu = possibility(lm.sweep(Y), lm.d)
    for a in (0.1, 0.5):
        cov = (mu[k0] >= a).mean()
        assert cov > 1 - a - 0.08, (a, cov)


def test_pipeline_detects_delayed_response():
    rng, events, U, W, t_h, TR, T = design(3)
    h = gamma_hrf(t_h, 8.0)
    Y = rng.normal(size=(T, 1200))
    Y[:, :400] += np.outer(U[1] @ h * 0.6 - U[0] @ h * 0.2, np.ones(400))
    o = analyze(Y, events, TR, W, np.array([-1.0, 1.0]), n_perm=4, hrf_cuts=True)
    assert np.median(o["ttp_mode"][:400]) == pytest.approx(8.0, abs=0.5)
    assert (o["t"][:400] > o["threshold_method"]).mean() > (o["t_canonical"][:400] > o["threshold_canonical"]).mean()
    assert (o["t"][400:] > o["threshold_method"]).mean() < 0.01
    # nested cuts contain the modal values
    assert np.all(o["tL_0.5"] <= o["t_modal"] + 1e-9) and np.all(o["t_modal"] <= o["tU_0.5"] + 1e-9)
    assert np.all(o["hrfL_0.5"] <= o["hrfU_0.5"])
    assert np.all((o["necessity"] >= 0) & (o["necessity"] <= 1))


def test_sign_restriction():
    """Restricted to positive contrasts, the most possible shape has a positive amplitude."""
    rng, _, U, W, t_h, _, T = design(4)
    Y = rng.normal(size=(T, 400))
    o = fuzzy_glm(Y, U, W, t_h, [0.0, 1.0], sign_restrict=True, whiten=False)
    fg1 = AlphaFGLM(U, W, [1.0])
    H, _ = candidate_family(t_h, DEFAULT_TTP, DEFAULT_DISP)
    amp, _ = candidate_stats(fg1, fg1.project(Y), H, [0.0, 1.0])
    some = (amp > 0).any(0)
    assert np.all(amp[o["mode"][some], np.flatnonzero(some)] > 0)


def test_microtime_operator_reproduces_the_hrf():
    """A brief event read at the scan times gives the HRF at those delays.

    A zero duration is a box of width dt, whose centre lies dt/2 after the onset.
    """
    TR, T, dt = 2.0, 40, 2.0 / 16
    t_h = np.arange(257) * dt
    h = gamma_hrf(t_h, 6.0)
    U = microtime_conv_matrix([10.0], [0.0], TR, T, len(t_h), dt)
    delay = np.arange(T) * TR + TR / 2 - 10.0 - dt / 2
    inside = (delay >= 0) & (delay <= 30)
    expected = np.interp(delay[inside], t_h, h)
    np.testing.assert_allclose(U[inside] @ h, expected, atol=2e-3)


def test_nifti_roundtrip(tmp_path):
    nib = pytest.importorskip("nibabel")
    from fglm.io import load_bold, save_map
    rng = np.random.default_rng(0)
    data = 100 + rng.normal(size=(4, 5, 3, 20))
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), tmp_path / "b.nii.gz")
    Y, mask, aff, _ = load_bold(str(tmp_path / "b.nii.gz"))
    assert Y.shape == (20, mask.sum())
    save_map(np.arange(mask.sum()), mask, aff, str(tmp_path / "m.nii.gz"))
    back = np.asarray(nib.load(tmp_path / "m.nii.gz").dataobj)
    assert np.array_equal(back[mask], np.arange(mask.sum()))
