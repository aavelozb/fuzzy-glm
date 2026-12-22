# fglm: fuzzy GLM for fMRI

Code for the paper

A. Veloz, Y. Chalco-Cano, W. El-Deredy, S. Chabert, A. Weinstein, C. Moraga, H. Allende and
P. A. Valdés-Sosa, "Fuzzy Hemodynamic Response Functions From Lagrange Multiplier Tests of
Model Misspecification", submitted to IEEE Transactions on Fuzzy Systems.

Instead of assuming the canonical HRF, the method estimates at every voxel a possibility
distribution over a family of two-gamma response shapes. Each shape is scored with the
Lagrange multiplier test of Cassidy et al. (2012); the scores give the possibility degrees,
and their α-cuts give a fuzzy HRF, a fuzzy amplitude and a fuzzy *t* statistic. The
amplitude is estimated by least squares over the shapes of the cuts, and each detection of
the canonical GLM is labelled shape-robust, shape-sensitive or a possible omission.

![Fuzzy GLM on a simulated voxel](docs/fuzzy-glm.png)

*Simulated voxel with a delayed response (time to peak 7 s). The canonical GLM misses it
(t = 2.1), while most of the fuzzy t lies above the threshold.*

The method only needs the preprocessed series, the onsets and the nuisance regressors, so it
can follow any preprocessing pipeline.

## Contents

- `python/` – the Python package `fglm` used in the paper, with the command `fglm-analyze`
  for NIfTI images and BIDS event files.
- `spm/FuzzyGLM/` – a toolbox for SPM12 that runs the method on a first-level `SPM.mat`
  (SPM → Tools → Fuzzy GLM in the batch editor).

The two give the same maps. `fglm_selftest` in MATLAB compares the toolbox with reference
results computed by the Python package.

## Python

```bash
pip install "./python[nifti]"
fglm-analyze --bold swasub-01_task-stop_bold.nii --events sub-01_task-stop_events.tsv \
    --conditions GO STOP --contrast -1 1 --confounds rp_sub-01_task-stop_bold.txt \
    --mask mask.nii --n-perm 20 --out results/sub-01
```

Requires Python 3.9 or later, NumPy and SciPy (NiBabel and pandas to read images and
event files). See `python/README.md` for the Python interface.

```python
from fglm import analyze
out = analyze(Y, events, TR, W, contrast=[-1, 1], n_perm=20)   # Y: scans x voxels
```

## SPM12

1. Copy `spm/FuzzyGLM` into `spm12/toolbox/` and restart SPM.
2. Specify the first-level model as usual. If you also estimate it and define contrasts, the
   toolbox reuses the mask and lets you pick a contrast by number.
3. In the batch editor, open SPM → Tools → Fuzzy GLM, select `SPM.mat` and the contrast.
   The images are written to `fglm/` inside the model folder.

Requires MATLAB R2016b or later (no extra toolboxes) or Octave 7 or later. See
`spm/FuzzyGLM/README.md`.

## Output maps

| Name | Content |
|---|---|
| `fglm_t`, `fglm_amp` | *t* statistic and contrast estimate of the method |
| `fglm_detect` | `fglm_t` above its threshold |
| `canonical_t`, `canonical_amp` | GLM with the canonical shape (time to peak 5 s) |
| `modal_t` | *t* of the most possible shape |
| `mode_ttp`, `mode_disp` | time to peak (s) and dispersion of the most possible shape |
| `inadequate` | 1 where even the best shape is rejected by the LM test |
| `necessity`, `possibility` | of activation, at the canonical threshold |
| `tL_a0.5`, `tU_a0.5` | α-cut of the fuzzy *t* statistic at α = 0.5 |
| `ampL_a0.5`, `ampU_a0.5` | α-cut of the fuzzy amplitude |
| `class_a0.5` | 1 shape-robust, 2 shape-sensitive, 3 possible omission |
| `hrfL_a0.5`, `hrfU_a0.5` | α-cut of the fuzzy HRF (optional) |

Thresholds are voxelwise (p = 0.001 by default) and not corrected for multiple comparisons.
With permutations of the trial labels, the threshold of each statistic is the 99.9th
percentile of its null distribution.

Default settings are those of the real-data analyses of the paper: 51 shapes (time to peak
from 2 to 10 s in steps of 0.5 s, dispersion 0.8, 1 and 1.2), stimulus and HRF sampled at
TR/16 and read at mid-volume, Laguerre basis of order 14 with weight t² e^(−t), levels
α = 0.1, ..., 0.9, Wilks calibration, AR(1) prewhitening, 128 s high-pass filter, 32 s HRF
and 20 permutations. The fuzzy HRF cuts are written about every second. With `--microtime 0` the
Python command samples everything once per TR, as in version 1.0.

## Citation

Please cite the paper above (see `CITATION.cff`) and

A. Veloz et al., "Fuzzy General Linear Modeling for Functional Magnetic Resonance Imaging
Analysis", IEEE Transactions on Fuzzy Systems, 28(1):100–111, 2020.
doi:10.1109/TFUZZ.2019.2936807

## License

MIT, see `LICENSE`. This is research software, not a medical device.
