function t = fglm_tinv_upper(p, df)
% FGLM_TINV_UPPER  One-sided Student threshold: P(T_df > t) = p, 0 < p < 0.5.
%   Solved by bisection on the incomplete beta function (no toolbox needed;
%   avoids the inaccurate betaincinv of some Octave versions).
sf = @(t) 0.5 * betainc(df ./ (df + t .^ 2), df / 2, 0.5);
lo = 0; hi = 1;
while sf(hi) > p, hi = 2 * hi; end
for it = 1:200
    mid = (lo + hi) / 2;
    if sf(mid) > p, lo = mid; else, hi = mid; end
    if hi - lo < 1e-13 * hi, break, end
end
t = (lo + hi) / 2;
