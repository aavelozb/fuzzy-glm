# fuzzy-glm

Fuzzy GLM for fMRI with a data-driven fuzzy hemodynamic response function (HRF).

Instead of assuming the canonical HRF, the method scores a family of two-gamma shapes at every
voxel with Lagrange multiplier (LM) tests. The scores give each shape a possibility degree, and
their α-cuts yield a fuzzy HRF, a fuzzy amplitude and a fuzzy *t* statistic.

![Fuzzy GLM on a simulated voxel](docs/fuzzy-glm.png)

*Simulated voxel with a delayed response (time to peak 7 s). The canonical GLM misses it
(t = 2.1), while most of the fuzzy t lies above the threshold.*

## Python

```bash
pip install "./python[nifti]"
fglm-analyze --bold swasub-01_bold.nii --events sub-01_events.tsv \
    --conditions GO STOP --contrast -1 1 --confounds rp_sub-01_bold.txt \
    --mask mask.nii --n-perm 20 --out results/sub-01
```

Input is a preprocessed 4D image, a BIDS `events.tsv` and the nuisance regressors (SPM `rp_*.txt`
or fMRIPrep `.tsv`). `fglm-analyze --help` lists every option. From Python:

```python
from fglm import analyze
out = analyze(Y, events, TR, W, contrast=[-1, 1], n_perm=20)   # Y: scans x voxels
```

## SPM12

1. Copy `spm/FuzzyGLM` into `spm12/toolbox/` and restart SPM.
2. Specify the first-level model as usual.
3. Open SPM → Tools → Fuzzy GLM in the batch editor, select `SPM.mat` and the contrast.

The maps are written to `fglm/` inside the model folder. MATLAB R2016b or later, or Octave 7.

## Output maps

| Map | Content |
|---|---|
| `fglm_t`, `fglm_amp` | *t* statistic and amplitude of the method |
| `canonical_t` | GLM with the canonical HRF |
| `mode_ttp` | time to peak of the most possible shape |
| `tL_a0.5`, `tU_a0.5` | α-cut of the fuzzy *t* at α = 0.5 |
| `class_a0.5` | 1 shape-robust, 2 shape-sensitive, 3 possible omission |

## Citation

A. Veloz, Y. Chalco-Cano, W. El-Deredy, S. Chabert, A. Weinstein, C. Moraga, H. Allende and
P. A. Valdés-Sosa, "Fuzzy Hemodynamic Response Functions From Lagrange Multiplier Tests of Model
Misspecification", submitted to *IEEE Transactions on Fuzzy Systems*.

## License

MIT
