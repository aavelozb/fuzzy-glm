# -*- coding: utf-8 -*-
"""Command line interface: fglm-analyze.

Example
-------
fglm-analyze --bold swasub-01_task-stop_bold.nii --events sub-01_task-stop_events.tsv \
    --conditions GO STOP --contrast -1 1 --confounds rp_sub-01_task-stop_bold.txt \
    --mask mask.nii --n-perm 20 --out results/sub-01
"""
import argparse
import json
import os
import time

import numpy as np

from . import __version__
from .io import load_bold, load_confounds, load_events, nuisance_matrix, repetition_time, save_map
from .pipeline import DEFAULT_ALPHAS, DEFAULT_DISP, DEFAULT_TTP, analyze


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fglm-analyze",
                                 description="Possibilistic fuzzy GLM of one preprocessed fMRI run.")
    ap.add_argument("--bold", required=True, help="preprocessed 4D image (NIfTI)")
    ap.add_argument("--events", required=True, help="BIDS events.tsv (onset, duration, trial_type)")
    ap.add_argument("--conditions", nargs="+", help="conditions to model (default: all trial types)")
    ap.add_argument("--contrast", nargs="+", type=float, required=True,
                    help="weights over the conditions, in the order of --conditions")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--tr", type=float, help="repetition time (s); default: sidecar JSON or header")
    ap.add_argument("--mask", help="3D mask image; default: mean-intensity mask")
    ap.add_argument("--confounds", help="rp_*.txt or confounds .tsv")
    ap.add_argument("--confound-columns", nargs="+", help="columns of the confounds .tsv")
    ap.add_argument("--hp-cutoff", type=float, default=128.0, help="high-pass cutoff (s)")
    ap.add_argument("--len-h", type=float, default=32.0, help="HRF length (s)")
    ap.add_argument("--microtime", type=int, default=16,
                    help="HRF and stimulus sampled every TR/MICROTIME (0: every TR, as in earlier versions)")
    ap.add_argument("--laguerre-a", type=float, default=2.0, help="exponent of the Laguerre weight t^a exp(-t)")
    ap.add_argument("--slice-ref", type=float, default=0.5,
                    help="reference slice time as a fraction of TR (0.5 = SPM default after slice timing)")
    ap.add_argument("--ttp", nargs=3, type=float, metavar=("MIN", "MAX", "STEP"),
                    default=(DEFAULT_TTP[0], DEFAULT_TTP[-1], 0.5), help="time-to-peak grid (s)")
    ap.add_argument("--disp", nargs="+", type=float, default=list(DEFAULT_DISP), help="dispersion grid")
    ap.add_argument("--alpha", type=float, default=0.5, help="level of the cut maps and of the classification")
    ap.add_argument("--n-perm", type=int, default=20, help="label permutations (0: nominal thresholds)")
    ap.add_argument("--p-voxel", type=float, default=1e-3, help="voxelwise level of the thresholds")
    ap.add_argument("--seed", type=int, default=20240909)
    ap.add_argument("--sign-restrict", action="store_true",
                    help="restrict the shapes to those with a positive contrast (Remark 1)")
    ap.add_argument("--calibration", choices=("wilks", "likelihood"), default="wilks")
    ap.add_argument("--no-whiten", action="store_true", help="skip the AR(1) prewhitening")
    ap.add_argument("--hrf-cuts", action="store_true", help="also write the fuzzy HRF cut as 4D images")
    ap.add_argument("--hrf-step", type=float, default=1.0, help="time step of the fuzzy HRF images (s)")
    a = ap.parse_args(argv)

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    TR = a.tr or repetition_time(a.bold)
    Y, mask, affine, header = load_bold(a.bold, a.mask)
    events, names = load_events(a.events, a.conditions)
    if len(a.contrast) != len(names):
        ap.error(f"--contrast has {len(a.contrast)} weights for {len(names)} conditions {names}")
    W = nuisance_matrix(Y.shape[0], TR, load_confounds(a.confounds, a.confound_columns), a.hp_cutoff)
    ttp = np.arange(a.ttp[0], a.ttp[1] + 1e-9, a.ttp[2])
    o = analyze(Y, events, TR, W, np.array(a.contrast), len_h=a.len_h, microtime=a.microtime or None,
                laguerre_a=a.laguerre_a, hrf_step=a.hrf_step, n_perm=a.n_perm, seed=a.seed,
                p_voxel=a.p_voxel, cut_levels=(a.alpha,), slice_ref=a.slice_ref, ttp_grid=ttp,
                disp_grid=tuple(a.disp), alphas=DEFAULT_ALPHAS, sign_restrict=a.sign_restrict,
                calibration=a.calibration, whiten=not a.no_whiten, hrf_cuts=a.hrf_cuts)
    al = f"{a.alpha:g}"
    maps = {"fglm_t": o["t"], "fglm_amp": o["amp"], "canonical_t": o["t_canonical"],
            "canonical_amp": o["amp_canonical"], "modal_t": o["t_modal"], "mode_ttp": o["ttp_mode"],
            "mode_disp": o["disp_mode"], "inadequate": o["inadequate"].astype(float),
            "necessity": o["necessity"], "possibility": o["possibility"],
            f"tL_a{al}": o[f"tL_{al}"], f"tU_a{al}": o[f"tU_{al}"],
            f"ampL_a{al}": o[f"ampL_{al}"], f"ampU_a{al}": o[f"ampU_{al}"],
            f"class_a{al}": o[f"class_{al}"].astype(float),
            "fglm_detect": (o["t"] > o["threshold_method"]).astype(float)}
    if a.hrf_cuts:
        maps[f"hrfL_a{al}"] = o[f"hrfL_{al}"]
        maps[f"hrfU_a{al}"] = o[f"hrfU_{al}"]
    for k, v in maps.items():
        save_map(v, mask, affine, os.path.join(a.out, k + ".nii.gz"))
    cls = o[f"class_{al}"]
    summary = dict(version=__version__, bold=os.path.abspath(a.bold), conditions=names,
                   contrast=list(a.contrast), TR=TR, T=int(Y.shape[0]), voxels=int(Y.shape[1]),
                   df=int(o["df"]), rho=o["rho"], n_candidates=int(o["n_candidates"]),
                   n_perm=a.n_perm, p_voxel=a.p_voxel, threshold_method=o["threshold_method"],
                   threshold_canonical=o["threshold_canonical"], alpha=a.alpha,
                   n_detect_method=int((o["t"] > o["threshold_method"]).sum()),
                   n_detect_canonical=int((o["t_canonical"] > o["threshold_canonical"]).sum()),
                   n_shape_robust=int((cls == 1).sum()), n_shape_sensitive=int((cls == 2).sum()),
                   n_possible_omission=int((cls == 3).sum()),
                   frac_inadequate=float(o["inadequate"].mean()),
                   sign_restrict=a.sign_restrict, calibration=a.calibration, microtime=a.microtime,
                   laguerre_a=a.laguerre_a, laguerre_off_span=o["off_span"],
                   hrf_times=[round(float(x), 4) for x in o["t_hrf"]] if a.hrf_cuts else None,
                   seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "fglm_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
