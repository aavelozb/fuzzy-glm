# -*- coding: utf-8 -*-
"""Multiple comparisons and map-comparison metrics."""
import numpy as np
from scipy import stats


def fdr_threshold(p, q=0.05, method="by"):
    """Benjamini-Hochberg ('bh') or Benjamini-Yekutieli ('by') p-value cutoff.

    Returns the largest p-value declared significant (0 if none).
    """
    p = np.asarray(p).ravel()
    p = p[np.isfinite(p)]
    m = len(p)
    if m == 0:
        return 0.0
    ps = np.sort(p)
    c = np.sum(1.0 / np.arange(1, m + 1)) if method == "by" else 1.0
    crit = np.arange(1, m + 1) / m * q / c
    ok = np.where(ps <= crit)[0]
    return float(ps[ok[-1]]) if len(ok) else 0.0


def t_to_p(t, df, one_sided=True):
    return stats.t.sf(t, df) if one_sided else 2 * stats.t.sf(np.abs(t), df)


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return 2.0 * np.logical_and(a, b).sum() / s if s > 0 else np.nan


def auc(scores_pos, scores_neg):
    """Area under the ROC curve by the Mann-Whitney statistic."""
    x = np.concatenate([scores_pos, scores_neg])
    r = stats.rankdata(x)
    n1, n0 = len(scores_pos), len(scores_neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_curve(scores_pos, scores_neg, n=200):
    thr = np.linspace(min(scores_neg.min(), scores_pos.min()),
                      max(scores_neg.max(), scores_pos.max()), n)
    tpr = np.array([(scores_pos > u).mean() for u in thr])
    fpr = np.array([(scores_neg > u).mean() for u in thr])
    return fpr, tpr
