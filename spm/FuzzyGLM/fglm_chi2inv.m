function x = fglm_chi2inv(P, k)
% FGLM_CHI2INV  Quantile of the chi-square law with k degrees of freedom (bisection; no toolbox).
cdf = @(x) gammainc(x / 2, k / 2);
lo = 0; hi = max(1, k);
while cdf(hi) < P, hi = 2 * hi; end
for it = 1:200
    mid = (lo + hi) / 2;
    if cdf(mid) < P, lo = mid; else, hi = mid; end
    if hi - lo < 1e-13 * hi, break, end
end
x = (lo + hi) / 2;
