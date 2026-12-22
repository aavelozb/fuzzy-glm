% Fuzzy GLM toolbox for SPM12
% Version 1.1.0
%
% Possibilistic fuzzy GLM for fMRI with a data-driven fuzzy HRF calibrated by
% Lagrange multiplier tests. MATLAB port of the Python package fglm.
%
% SPM interface
%   tbx_cfg_fglm          - batch entry (SPM > Tools > Fuzzy GLM)
%   fglm_spm              - run the method on a first-level SPM.mat
%
% Method (no SPM or toolbox needed)
%   fglm_analyze          - design, permutation thresholds and maps
%   fglm_fit              - whole-brain fuzzy GLM (Algorithm 1)
%   fglm_event_conv       - events convolved at microtime resolution
%   fglm_gamma_hrf        - two-gamma HRF (time-to-peak, dispersion)
%   fglm_candidate_family - grid of candidate shapes
%   fglm_laguerre         - Laguerre alternative of the LM test
%   fglm_dct              - discrete cosine high-pass set
%   fglm_ar1_whitener     - block AR(1) whitening
%   fglm_estimate_rho     - pooled AR(1) coefficient
%   fglm_options          - default options
%   fglm_tinv_upper, fglm_chi2inv, fglm_quantile - distribution helpers
%
% Checks
%   fglm_selftest         - compare with the reference results of the Python package
%   tests/fglm_spm_demo.m - end-to-end demo on simulated images through SPM
