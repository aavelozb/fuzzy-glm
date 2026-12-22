function X = fglm_dct(T, TR, cutoff)
% FGLM_DCT  Constant plus discrete cosine set below the cutoff period (SPM style).
if nargin < 3 || isempty(cutoff), cutoff = 128; end
n = (0:T - 1)';
if isinf(cutoff), K = 0; else, K = floor(2 * T * TR / cutoff); end
X = zeros(T, K + 1);
X(:, 1) = 1 / sqrt(T);
for k = 1:K
    X(:, k + 1) = sqrt(2 / T) * cos(pi * (2 * n + 1) * k / (2 * T));
end
