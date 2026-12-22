function h = fglm_gamma_hrf(t, ttp, disp, ratio, under_delay)
% FGLM_GAMMA_HRF  Two-gamma HRF indexed by time-to-peak and dispersion (peak = 1).
%   h = fglm_gamma_hrf(t, ttp, disp)
%   h(t) = g(t; ttp/disp, disp) - ratio * g(t; (ttp+under_delay)/disp, disp),
%   with g(t; a, b) = t^a exp(-t/b) / (Gamma(a+1) b^(a+1)) (mode a*b).
%   Defaults: ttp = 5 s (canonical member), disp = 1, ratio = 1/6,
%   under_delay = 10 s. Same function as fglm.hrf.gamma_hrf in Python.
if nargin < 2 || isempty(ttp), ttp = 5; end
if nargin < 3 || isempty(disp), disp = 1; end
if nargin < 4 || isempty(ratio), ratio = 1/6; end
if nargin < 5 || isempty(under_delay), under_delay = 10; end
t  = t(:);
a1 = ttp / disp; a2 = (ttp + under_delay) / disp;
lt = log(max(t, 1e-12));
g1 = exp(a1 * lt - t / disp - gammaln(a1 + 1) - (a1 + 1) * log(disp));
g2 = exp(a2 * lt - t / disp - gammaln(a2 + 1) - (a2 + 1) * log(disp));
h  = g1 - ratio * g2;
h(t <= 0) = 0;
m = max(h);
if m > 0, h = h / m; end
