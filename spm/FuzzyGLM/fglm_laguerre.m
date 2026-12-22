function B = fglm_laguerre(t, q, a)
% FGLM_LAGUERRE  Weighted Laguerre functions L_j^(a)(t) t^a exp(-t), j = 0..q-1.
%   Flexible alternative of the LM test (Cassidy et al., 2012).
if nargin < 2 || isempty(q), q = 14; end
if nargin < 3 || isempty(a), a = 5; end
t = t(:); n = numel(t);
L = zeros(n, q);
L(:, 1) = 1;
if q > 1, L(:, 2) = 1 + a - t; end
for k = 1:q - 2      % L_{k+1} = ((2k+1+a-t) L_k - (k+a) L_{k-1}) / (k+1)
    L(:, k + 2) = ((2 * k + 1 + a - t) .* L(:, k + 1) - (k + a) * L(:, k)) / (k + 1);
end
B = L .* (t .^ a .* exp(-t));
