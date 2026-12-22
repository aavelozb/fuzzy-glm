function out = fglm_fit(Y, U, W, t_h, c, opt)
% FGLM_FIT  Fuzzy GLM of every column of Y (Algorithm 1 of the paper).
%
%   out = fglm_fit(Y, U, W, t_h, c, opt)
%
%   Y    scans x voxels, in percent signal change
%   U    cell array, one convolution operator per condition (fglm_event_conv)
%   W    nuisance regressors, including the constant
%   t_h  peristimulus times of the HRF samples (s)
%   c    contrast over the conditions
%   opt  options; see fglm_options for the list and the defaults
%
%   Main fields of out (one value per voxel unless stated):
%     t, amp, theta       interactive alpha-cut estimate (theta: conditions x voxels)
%     t_canonical, amp_canonical   GLM with the canonical member of the family
%     t_modal, mode, ttp_mode, disp_mode   most possible shape
%     inadequate          the best shape fails the LM adequacy test
%     necessity, possibility   of t > opt.threshold
%     tL, tU, ampL, ampU  alpha-cuts at opt.cut_levels (one row per level)
%     hrfL, hrfU          cuts of the fuzzy HRF at the times t_hrf, with opt.hrf_cuts
%
%   Same computations as fglm.pipeline.fuzzy_glm in Python.

if nargin < 6
    opt = struct();
end
opt = fglm_options(opt);
[T, nvox] = size(Y);
p = numel(U);
t_h = t_h(:);
c = c(:);
if numel(c) ~= p
    error('fglm:contrast', 'The contrast has %d weights for %d conditions.', numel(c), p);
end

[H, G] = fglm_candidate_family(t_h, opt.ttp_grid, opt.disp_grid);
ncand = size(H, 1);
d = size(G, 2);
h_can = fglm_gamma_hrf(t_h, 5);

% Whitening and projection onto the complement of the nuisance space.
if opt.whiten
    if isempty(opt.rho)
        opt.rho = fglm_estimate_rho(Y, U, W, h_can, opt.batch);
    end
    runs = opt.run_lengths;
    if isempty(runs)
        runs = T;
    end
    K = fglm_ar1_whitener(runs, opt.rho);
else
    K = eye(T);
end
KW = K * W;
MW = eye(T) - KW * pinv(KW);
S = cell(1, p);
for j = 1:p
    S{j} = MW * (K * U{j});
end
df = T - rank(KW) - p;
if isempty(opt.threshold)
    opt.threshold = fglm_tinv_upper(1e-3, df);
end

% Laguerre alternative of the LM test: orthonormal basis of its span.
L = fglm_laguerre(t_h, opt.q, opt.laguerre_a);
Z = [];
for j = 1:p
    Z = [Z, S{j} * L]; %#ok<AGROW>
end
[QZ, sv] = svd(Z, 'econ');
sv = diag(sv);
QZ = QZ(:, sv > 1e-9 * sv(1));
adequacy = fglm_chi2inv(opt.adequacy_level, size(QZ, 2) - p);

% Design of every candidate; the canonical shape goes last.
shapes = [H; h_can'];
X = cell(size(shapes, 1), 1);
XtX_inv = cell(size(shapes, 1), 1);
for m = 1:size(shapes, 1)
    X{m} = zeros(T, p);
    for j = 1:p
        X{m}(:, j) = S{j} * shapes(m, :)';
    end
    XtX_inv{m} = pinv(X{m}' * X{m});
end
hrf_every = opt.hrf_every;
if isempty(hrf_every)
    hrf_every = 1;
end
hrf_samples = 1:hrf_every:numel(t_h);

out.t = zeros(1, nvox);
out.t_canonical = zeros(1, nvox);
if ~opt.minimal
    nlev = numel(opt.cut_levels);
    out.amp = zeros(1, nvox);
    out.amp_canonical = zeros(1, nvox);
    out.t_modal = zeros(1, nvox);
    out.mode = zeros(1, nvox);
    out.ttp_mode = zeros(1, nvox);
    out.disp_mode = zeros(1, nvox);
    out.inadequate = false(1, nvox);
    out.necessity = zeros(1, nvox);
    out.possibility = zeros(1, nvox);
    out.tL = zeros(nlev, nvox);
    out.tU = zeros(nlev, nvox);
    out.ampL = zeros(nlev, nvox);
    out.ampU = zeros(nlev, nvox);
    out.theta = zeros(p, nvox);
    if opt.hrf_cuts
        out.hrfL = zeros(numel(hrf_samples), nvox, nlev);
        out.hrfU = zeros(numel(hrf_samples), nvox, nlev);
    end
end

for first = 1:opt.batch:nvox
    vox = first:min(nvox, first + opt.batch - 1);
    nb = numel(vox);
    R = MW * (K * Y(:, vox));
    rr = sum(R .^ 2, 1);
    rss_z = rr - sum((QZ' * R) .^ 2, 1);

    % GLM of every candidate: LM statistic, contrast estimate and t.
    lm = zeros(ncand, nb);
    amp = zeros(ncand + 1, nb);
    tval = zeros(ncand + 1, nb);
    for m = 1:ncand + 1
        b = X{m}' * R;
        theta = XtX_inv{m} * b;
        rss = rr - sum(theta .* b, 1);
        amp(m, :) = c' * theta;
        tval(m, :) = amp(m, :) ./ sqrt(max(max(rss, 0) / df * (c' * XtX_inv{m} * c), 1e-300));
        if m <= ncand
            lm(m, :) = df * max(1 - rss_z ./ max(rss, 1e-300), 0);
        end
    end
    amp_can = amp(end, :);
    t_can = tval(end, :);
    amp = amp(1:ncand, :);
    tval = tval(1:ncand, :);

    [mode, mu] = possibility(lm, d, amp, opt);
    at_mode = sub2ind([ncand nb], mode, 1:nb);

    [theta, t] = alpha_cut_fit(R, rr, H, mu, at_mode, opt.alphas, S, c, df);
    out.t(vox) = t;
    out.t_canonical(vox) = t_can;
    if opt.minimal
        continue
    end

    out.theta(:, vox) = theta;
    out.amp(vox) = c' * theta;
    out.amp_canonical(vox) = amp_can;
    out.t_modal(vox) = tval(at_mode);
    out.mode(vox) = mode;
    out.ttp_mode(vox) = G(mode, 1)';
    if d > 1
        out.disp_mode(vox) = G(mode, 2)';
    else
        out.disp_mode(vox) = opt.disp_grid(1);
    end
    out.inadequate(vox) = lm(at_mode) > adequacy;

    above = tval > opt.threshold;
    out.possibility(vox) = max(mu .* above, [], 1);
    out.necessity(vox) = 1 - max(mu .* ~above, [], 1);

    for i = 1:numel(opt.cut_levels)
        in_cut = mu >= opt.cut_levels(i);
        in_cut(at_mode) = true;               % the cut is never empty
        [out.tL(i, vox), out.tU(i, vox)] = cut_range(tval, in_cut);
        [out.ampL(i, vox), out.ampU(i, vox)] = cut_range(amp, in_cut);
        if opt.hrf_cuts
            for n = 1:numel(hrf_samples)
                h_n = repmat(H(:, hrf_samples(n)), 1, nb);
                [out.hrfL(n, vox, i), out.hrfU(n, vox, i)] = cut_range(h_n, in_cut);
            end
        end
    end
end

out.df = df;
out.rho = opt.rho;
out.threshold = opt.threshold;
out.adequacy_threshold = adequacy;
out.H = H;
out.G = G;
out.t_h = t_h;
out.t_hrf = t_h(hrf_samples);
out.n_candidates = ncand;
out.opt = opt;
end


function [mode, mu] = possibility(lm, d, amp, opt)
% Most possible shape and possibility degrees from the LM statistics.
if opt.sign_restrict
    % Remark 1: only shapes with a positive contrast estimate. A voxel
    % without any keeps the unrestricted distribution.
    allowed = amp > 0;
    allowed(:, ~any(allowed, 1)) = true;
    lm(~allowed) = Inf;
end
[lm_min, mode] = min(lm, [], 1);
dV = lm - lm_min;
if strcmpi(opt.calibration, 'wilks')
    mu = gammainc(dV / 2, d / 2, 'upper');      % P(chi2_d > dV)
else
    mu = exp(-dV / 2);
end
mu(~isfinite(dV)) = 0;
end


function [theta, t] = alpha_cut_fit(R, rr, H, mu, at_mode, alphas, S, c, df)
% Interactive alpha-cut least squares with omega = 0: least squares with the
% weighted mean shape of the cuts, one fit per voxel.
[ncand, nb] = size(mu);
p = numel(S);
alphas = alphas(:)';
psi = ones(size(alphas)) / numel(alphas);
w = zeros(ncand, nb);
for k = 1:numel(alphas)
    in_cut = mu >= alphas(k);
    in_cut(at_mode) = true;
    w = w + (psi(k) ./ sum(in_cut, 1)) .* in_cut;
end
hbar = H' * w;

% Regressors of the mean shape, one column per voxel and condition.
Xbar = cell(1, p);
for j = 1:p
    Xbar{j} = S{j} * hbar;
end
A = zeros(p, p, nb);
b = zeros(p, nb);
for j = 1:p
    b(j, :) = sum(Xbar{j} .* R, 1);
    for k = 1:p
        A(j, k, :) = reshape(sum(Xbar{j} .* Xbar{k}, 1), 1, 1, nb);
    end
end
A_inv = page_pinv(A);
theta = reshape(sum(A_inv .* reshape(b, 1, p, nb), 2), p, nb);
A_theta = reshape(sum(A .* reshape(theta, 1, p, nb), 2), p, nb);
rss = rr - 2 * sum(theta .* b, 1) + sum(theta .* A_theta, 1);
s2 = max(rss, 0) / df;

% Var(c'theta) = s2 c' A^+ c, since A^+ A A^+ = A^+ for symmetric A.
cAc = zeros(1, nb);
for j = 1:p
    for k = 1:p
        cAc = cAc + c(j) * c(k) * reshape(A_inv(j, k, :), 1, nb);
    end
end
t = (c' * theta) ./ sqrt(max(s2 .* cAc, 1e-300));
end


function [lo, hi] = cut_range(values, in_cut)
% Smallest and largest value over the shapes of the cut, for every voxel.
x = values;
x(~in_cut) = Inf;
lo = min(x, [], 1);
x = values;
x(~in_cut) = -Inf;
hi = max(x, [], 1);
end


function Ai = page_pinv(A)
% Pseudo-inverse of every page of A (p x p x voxels). Closed forms for one
% and two conditions, pinv otherwise.
[p, ~, nb] = size(A);
Ai = zeros(size(A));
if p == 1
    a = A(1, 1, :);
    Ai(1, 1, :) = (a > 0) ./ max(a, realmin);
elseif p == 2
    a = A(1, 1, :);
    b = A(1, 2, :);
    c = A(2, 1, :);
    d = A(2, 2, :);
    dt = a .* d - b .* c;
    Ai(1, 1, :) = d ./ dt;
    Ai(1, 2, :) = -b ./ dt;
    Ai(2, 1, :) = -c ./ dt;
    Ai(2, 2, :) = a ./ dt;
    singular = abs(dt) <= 1e-12 * max(abs(a .* d), realmin);
    for v = find(singular(:))'
        Ai(:, :, v) = pinv(A(:, :, v));
    end
else
    for v = 1:nb
        Ai(:, :, v) = pinv(A(:, :, v));
    end
end
end
