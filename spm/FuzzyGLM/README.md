# Fuzzy GLM toolbox for SPM12

MATLAB version of the Python package `fglm`, with an SPM12 batch interface. It runs
the possibilistic fuzzy GLM on a first-level model that you specify in SPM as
usual.

## Installation

1. Copy this folder (`FuzzyGLM`) into `spm12/toolbox/`.
2. Restart SPM (`spm fmri`). The method appears in the batch editor under
   **SPM → Tools → Fuzzy GLM**.
3. Optional check: `fglm_selftest` in the MATLAB command window compares every
   output with reference results of the Python package.

No MATLAB toolbox is needed (only base MATLAB R2016b or later, or Octave 7 or
later). It was tested with SPM12 (r7771) under GNU Octave 8.4.

## Use

1. **Specify the first-level model** (Stats → fMRI model specification) with your
   preprocessed scans, conditions, motion regressors and high-pass filter.
   Estimating it and defining contrasts is optional but recommended: the
   toolbox then reuses SPM's `mask.nii` and lets you choose a contrast by number.
2. **Batch editor → SPM → Tools → Fuzzy GLM**
   * *Select SPM.mat*
   * *Contrast*: the number of a T contrast of the Contrast Manager, or a vector
     with one weight per condition and session (ordered session by session).
     With an SPM contrast, its weights on the first basis function of every
     condition are used, so models with time and dispersion derivatives work too.
   * *Time-to-peak grid*, *Dispersion grid*: candidate family (default 2:0.5:10 s
     × 0.8 / 1 / 1.2, as in the paper). The stimulus and the HRF are sampled
     at SPM's microtime resolution (`fMRI_T`, 16 by default) and read at the
     reference slice (`fMRI_T0`).
   * *Level alpha*: level of the cut maps and of the classification (0.5).
   * *Label permutations*: 20 by default; 0 uses nominal Student thresholds.
     Permutations need at least two conditions per session.
   * *Restrict to positive contrast*: Remark 1 of the paper (block designs).
   * *Write fuzzy HRF cut*: one 4D image per bound, with a volume about every second
     of peristimulus time.
3. The images are written to `<folder of SPM.mat>/fglm/` (NaN outside the
   mask), with `fglm_results.mat` and `fglm_summary.json`. Open them with
   *Display* or *Check Reg*, e.g. `class_a0.5.nii` over the anatomy.

From a script:

```matlab
matlabbatch{1}.spm.tools.fglm.spmmat = {'/data/sub-01/glm/SPM.mat'};
matlabbatch{1}.spm.tools.fglm.contrast.index = 1;
matlabbatch{1}.spm.tools.fglm.nperm = 20;
spm_jobman('run', matlabbatch);
% or directly:  fglm_spm('/data/sub-01/glm/SPM.mat', 1, struct('nperm', 20))
```

`tests/fglm_spm_demo.m` simulates a run with a delayed and a canonical cluster,
specifies and estimates the SPM model, and runs the toolbox through the batch.

## Relation to the SPM model

Taken from `SPM.mat`: scans, onsets and durations of every condition and
session (seconds or scans), user regressors (`SPM.Sess.C`, e.g. motion), the
high-pass cutoff, the TR, the microtime onset (`fmri_t0 / fmri_t`, which sets
the sampling instant of the scans) and the mask of an estimated model.

Not used: SPM's HRF basis, its filtered design and its ReML whitening. The
method builds its own candidate HRFs, DCT high-pass set and pooled AR(1)
prewhitening, as in the paper and the Python package, so the results of both
implementations coincide. Every condition of every session has its own
amplitude, and all of them share the response shape of the voxel. Parametric
modulators are ignored (with a warning).

## Functions

`fglm_fit` (Algorithm 1 for a matrix of time series) and `fglm_analyze`
(design, permutations, maps) can be used without SPM; see `Contents.m`.
