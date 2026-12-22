function q = fglm_quantile(x, p)
% FGLM_QUANTILE  Linear-interpolation quantile (numpy default, R type 7). No toolbox needed.
x = sort(x(:)); n = numel(x);
h = (n - 1) * p + 1; lo = floor(h); hi = min(lo + 1, n);
q = x(lo) + (h - lo) * (x(hi) - x(lo));
