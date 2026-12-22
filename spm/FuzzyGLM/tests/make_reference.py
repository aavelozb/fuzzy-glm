"""Reference results of the Python package for the MATLAB self-test (fglm_selftest.m).

    python make_reference.py            writes fglm_reference.mat next to this file

Simulated run: 2 conditions, T = 160, TR = 2 s, 600 voxels (200 active with a
delayed response), drift and confounds, AR(1) noise.
"""
import os
import sys

import numpy as np
from scipy.io import savemat

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "python"))
from fglm import analyze, build_design, dct_highpass, gamma_hrf, hrf_grid  # noqa: E402

rng = np.random.default_rng(11)
TR, T, V = 2.0, 160, 600
on = np.sort(rng.choice(np.arange(6.0, T * TR - 36, 3.0), 50, replace=False)) + 0.3
lab = rng.integers(0, 2, len(on))
events = [(on[lab == k], np.where(k == 0, 0.0, 1.5) * np.ones((lab == k).sum())) for k in range(2)]
t_h = hrf_grid(TR)
U = build_design(events, TR, T, t_h)
conf = rng.normal(size=(T, 3)).cumsum(axis=0) * 0.05
W = np.column_stack([dct_highpass(T, TR, 128.0), conf - conf.mean(0)])
e = np.zeros((T, V)); x = rng.normal(size=(T, V))
for t in range(T):
    e[t] = (0.3 * e[t - 1] if t else 0) + x[t]
Y = e + conf @ rng.normal(size=(3, V))
Y[:, :200] += np.outer(U[1] @ gamma_hrf(t_h, 8.0) * 0.8 - U[0] @ gamma_hrf(t_h, 8.0) * 0.2, np.ones(200))
c = np.array([-1.0, 1.0])
n_perm, seed = 3, 5
# the permutations that permutation_null draws, for the MATLAB side
lab_all = np.concatenate([np.full(len(ev[0]), i) for i, ev in enumerate(events)])
r = np.random.default_rng(seed)
perms = np.array([r.permutation(lab_all) for _ in range(n_perm)], float)
o = analyze(Y, events, TR, W, c, n_perm=n_perm, seed=seed, hrf_cuts=True, sign_restrict=False)
o2 = analyze(Y, events, TR, W, c, n_perm=0, sign_restrict=True, calibration="likelihood")
ref = dict(Y=Y, W=W, TR=TR, c=c, perms=perms, n_perm=n_perm,
           onsets=np.array([ev[0] for ev in events], dtype=object),
           durations=np.array([ev[1] for ev in events], dtype=object))
keys = ["t", "t_canonical", "amp", "amp_canonical", "t_modal", "ttp_mode", "disp_mode", "inadequate",
        "necessity", "possibility", "tL_0.5", "tU_0.5", "ampL_0.5", "ampU_0.5", "class_0.5",
        "hrfL_0.5", "hrfU_0.5", "theta"]
for k in keys:
    ref["py_" + k.replace(".", "")] = np.asarray(o[k], float)
ref["py_t_hrf"] = o["t_hrf"]
for k in ("rho", "threshold_method", "threshold_canonical", "df", "adequacy_threshold", "threshold"):
    ref["py_" + k] = float(o[k])
ref["py_null"] = o["null"].astype(float)
for k in ("t", "t_modal", "necessity", "possibility", "ttp_mode", "inadequate"):
    ref["py2_" + k] = np.asarray(o2[k], float)
ref["py2_threshold"] = float(o2["threshold"])
savemat(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fglm_reference.mat"), ref, do_compression=True)
print("written; rho", o["rho"], "thresholds", o["threshold_method"], o["threshold_canonical"])
