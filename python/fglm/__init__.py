# -*- coding: utf-8 -*-
"""fglm: possibilistic fuzzy GLM for fMRI with a data-driven fuzzy HRF.

Pipeline: LMSweep (LM statistics over a candidate family of HRF shapes)
-> possibility distribution of the shape -> alpha-cuts of the fuzzy HRF,
fuzzy amplitude and fuzzy t statistic (extension principle) -> interactive
alpha-cut least-squares estimate (icut_fit) -> necessity and possibility of
activation. ``fuzzy_glm`` and ``analyze`` run the whole procedure.
"""
__version__ = "1.1.0"

from .hrf import (gamma_hrf, glover_hrf, canonical_hrf, laguerre_basis, fir_basis,
                  candidate_family, informed_basis, time_to_peak, fwhm)
from .design import (toeplitz_conv, event_conv_matrix, microtime_conv_matrix, legendre_drift,
                     dct_highpass, residual_projector)
from .noise import ar1_coefficient, ar1_whitener, ar_simulate
from .lm import LMSweep
from .fuzzy import alpha_cuts, lr_summary, membership_from_cuts, expert_fuzzy_hrf
from .afglm import AlphaFGLM, BasisGLM
from .icut import cut_weights, icut_fit
from .band import BandHRF
from .sim import SimDesign
from .stats import fdr_threshold, t_to_p, dice, auc, roc_curve
from .pipeline import (fuzzy_glm, analyze, permutation_null, build_design, hrf_grid,
                       candidate_stats, possibility, classify, estimate_rho, block_whitener,
                       nominal_threshold)

__all__ = [n for n in dir() if not n.startswith("_")]
