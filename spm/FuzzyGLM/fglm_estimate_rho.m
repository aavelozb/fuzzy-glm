function rho = fglm_estimate_rho(Y, U, W, h, batch)
% FGLM_ESTIMATE_RHO  Pooled (median) lag-one autocorrelation of the residual of the fit with h.
if nargin < 5 || isempty(batch), batch = 20000; end
[T, V] = size(Y); p = numel(U);
MW = eye(T) - W * pinv(W);
X = zeros(T, p);
for j = 1:p, X(:, j) = MW * U{j} * h(:); end
P = pinv(X);
r = zeros(1, V);
for b0 = 1:batch:V
    vi = b0:min(V, b0 + batch - 1);
    R = MW * Y(:, vi);
    E = R - X * (P * R);
    E = E - mean(E, 1);
    num = sum(E(2:end, :) .* E(1:end - 1, :), 1);
    den = sum(E .^ 2, 1);
    r(vi) = (den > 0) .* num ./ max(den, 1e-12);
end
rho = median(r);
