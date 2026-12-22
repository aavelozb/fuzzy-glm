function K = fglm_ar1_whitener(run_lengths, rho)
% FGLM_AR1_WHITENER  Block-diagonal AR(1) whitening matrix, one block per run.
T = sum(run_lengths); K = zeros(T); i0 = 0;
for n = run_lengths(:)'
    Kb = eye(n);
    for t = 2:n, Kb(t, t - 1) = -rho; end
    Kb(1, 1) = sqrt(1 - rho ^ 2);
    K(i0 + (1:n), i0 + (1:n)) = Kb; i0 = i0 + n;
end
