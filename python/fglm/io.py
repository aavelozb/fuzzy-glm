# -*- coding: utf-8 -*-
"""Reading preprocessed runs and writing maps (NIfTI, BIDS events, confounds).

The method needs only the preprocessed series, the trial onsets and the
nuisance regressors, so it can follow any pipeline (SPM, FSL, fMRIPrep).
"""
import json
import os

import numpy as np

from .design import dct_highpass


def load_bold(path, mask=None, mask_frac=0.4):
    """Read a 4D image and return Y (T x V, percent signal change), mask, affine, header.

    mask: path of a 3D mask image or a boolean array; by default the voxels
    whose mean exceeds mask_frac times the mean of the positive voxels.
    """
    import nibabel as nib
    img = nib.load(path)
    data = np.asarray(img.dataobj, np.float32)
    if mask is None:
        m = data.mean(axis=3)
        mask = m > mask_frac * m[m > 0].mean()
    elif isinstance(mask, (str, os.PathLike)):
        mask = np.asarray(nib.load(mask).dataobj) > 0
    mask = np.asarray(mask, bool)
    Y = data[mask].T.astype(float)
    mu = Y.mean(axis=0, keepdims=True)
    Y = 100.0 * (Y - mu) / np.maximum(np.abs(mu), 1e-6)
    return Y, mask, img.affine, img.header


def repetition_time(bold_path, sidecar=None):
    """TR from the BIDS sidecar JSON, or from the NIfTI header."""
    if sidecar is None:
        base = str(bold_path)
        for ext in (".nii.gz", ".nii"):
            if base.endswith(ext):
                base = base[: -len(ext)]
        sidecar = base + ".json"
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            return float(json.load(f)["RepetitionTime"])
    import nibabel as nib
    return float(nib.load(bold_path).header.get_zooms()[3])


def load_events(path, conditions=None, type_column="trial_type"):
    """BIDS events.tsv -> list of (onsets, durations), one per condition, and the names."""
    import pandas as pd
    ev = pd.read_csv(path, sep="\t")
    if conditions is None:
        conditions = sorted(ev[type_column].dropna().unique().tolist())
    out = []
    for c in conditions:
        e = ev[ev[type_column] == c]
        if len(e) == 0:
            raise ValueError(f"condition {c!r} has no events in {path}")
        out.append((e["onset"].to_numpy(float), e["duration"].to_numpy(float)))
    return out, list(conditions)


def load_confounds(path, columns=None):
    """Confound regressors: SPM rp_*.txt (whitespace) or a TSV with a header."""
    if path is None:
        return None
    if str(path).endswith(".tsv"):
        import pandas as pd
        df = pd.read_csv(path, sep="\t")
        if columns is not None:
            df = df[list(columns)]
        return df.fillna(0.0).to_numpy(float)
    return np.loadtxt(path, ndmin=2)


def nuisance_matrix(T, TR, confounds=None, hp_cutoff=128.0):
    """Discrete cosine high-pass set (with constant) plus centered confounds."""
    W = dct_highpass(T, TR, hp_cutoff)
    if confounds is not None:
        C = np.asarray(confounds, float)
        W = np.column_stack([W, C - C.mean(axis=0)])
    return W


def save_map(values, mask, affine, path, header=None, fill=0.0):
    """Write in-mask values (V,) or (k, V) as a 3D or 4D NIfTI image."""
    import nibabel as nib
    values = np.asarray(values)
    if values.ndim == 1:
        vol = np.full(mask.shape, fill, np.float32)
        vol[mask] = values
    else:
        vol = np.full(mask.shape + (values.shape[0],), fill, np.float32)
        vol[mask] = values.T
    img = nib.Nifti1Image(vol, affine)
    img.header.set_xyzt_units("mm", "sec")
    nib.save(img, path)
    return path
