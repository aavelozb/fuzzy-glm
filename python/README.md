# fglm (Python)

Reference implementation of the possibilistic fuzzy GLM with a data-driven fuzzy
HRF calibrated by Lagrange multiplier tests.

```bash
pip install ".[nifti]"        # from this folder; [test] adds pytest
pytest -q tests               # 7 tests, a few seconds
```

## Command line

```bash
fglm-analyze --bold swasub-01_task-stop_bold.nii --events sub-01_task-stop_events.tsv \
    --conditions GO STOP --contrast -1 1 --confounds rp_sub-01_task-stop_bold.txt \
    --mask mask.nii --n-perm 20 --out results/sub-01
```

* `--bold`: preprocessed 4D image (realigned, slice-time corrected, normalized,
  smoothed; any pipeline). The series are converted to percent signal change.
* `--events`: BIDS `events.tsv` (`onset`, `duration`, `trial_type`, in seconds).
* `--confounds`: SPM `rp_*.txt` or an fMRIPrep-style `.tsv` (`--confound-columns`).
* `--slice-ref 0.5`: scans are sampled at `n·TR + 0.5·TR` (SPM default after slice timing).
* `--sign-restrict`: restrict the shapes to a positive contrast (Remark 1 of the paper, block designs).
* `--n-perm 0`: nominal Student thresholds instead of permutations.
* `--hrf-cuts`: also write the α-cut of the fuzzy HRF as 4D images (one volume every
  `--hrf-step` seconds, 1 s by default).
* `--microtime 16`: stimulus and HRF sampled every TR/16 (`0` samples once per TR, as in version 1.0).
* `--ttp MIN MAX STEP`: times to peak of the candidate family (default 2 10 0.5); `--laguerre-a 2`: weight t^a e^(−t) of the Laguerre alternative.

`fglm-analyze --help` lists every option. The maps and `fglm_summary.json`
(thresholds, detections, numbers of shape-robust, shape-sensitive and possible
omission voxels) are written to `--out`.

## Python API

```python
import numpy as np
from fglm import analyze, fuzzy_glm, build_design, hrf_grid
from fglm.io import load_bold, load_events, load_confounds, nuisance_matrix, save_map

Y, mask, affine, _ = load_bold("swa_bold.nii", mask="mask.nii")      # T x V, percent signal change
events, names = load_events("events.tsv", ["GO", "STOP"])            # [(onsets, durations), ...]
TR = 2.0
W = nuisance_matrix(Y.shape[0], TR, load_confounds("rp.txt"), hp_cutoff=128.0)

o = analyze(Y, events, TR, W, contrast=np.array([-1.0, 1.0]), n_perm=20)
save_map(o["t"], mask, affine, "fglm_t.nii.gz")
print(o["threshold_method"], o["threshold_canonical"])
```

`analyze` builds the design, runs the permutations and returns the maps of the
observed data. `fuzzy_glm(Y, U_list, W, t_h, contrast, ...)` runs Algorithm 1 for
any design given as convolution operators, for example with several runs
(`run_lengths=` for the block whitening). `hrf_grid(TR)` gives the microtime HRF
grid and `build_design(events, TR, T, t_h)` the operators (`microtime_conv_matrix`;
`event_conv_matrix` for TR sampling).

Main keys of the result: `t`, `amp`, `theta`, `t_canonical`, `amp_canonical`,
`t_modal`, `mode`, `ttp_mode`, `disp_mode`, `inadequate`, `necessity`,
`possibility`, `tL_0.5`, `tU_0.5`, `ampL_0.5`, `ampU_0.5`, `class_0.5`,
`hrfL_0.5`, `hrfU_0.5` (with `hrf_cuts=True`), `df`, `rho`, `H` (candidates),
`gamma` (their parameters).

## Modules

| Module | Content |
|---|---|
| `pipeline` | `fuzzy_glm`, `analyze`, `permutation_null`, `classify` (whole-brain procedure) |
| `lm` | `LMSweep`: LM statistics over the candidate family (regression form; `form="pinv"` reproduces results before December 2026) |
| `icut` | interactive α-cut least squares (`icut_fit`, `cut_weights`) |
| `fuzzy` | α-cuts by the extension principle, expert fuzzy HRF of Veloz et al. (2020) |
| `afglm` | α-cut fuzzy GLM with bound models (Veloz et al., 2020) and basis-set GLMs |
| `band` | interval-valued (non-parametric) HRF with KKT multipliers |
| `hrf`, `design`, `noise` | HRF families and bases, convolution operators, DCT, AR(1) |
| `sim`, `stats` | simulation design of the paper, FDR, AUC, Dice |
| `io`, `cli` | NIfTI / BIDS input and output, `fglm-analyze` |

`examples/simulated_voxel.py` runs the method on simulated voxels and prints the
fuzzy quantities of one of them.
