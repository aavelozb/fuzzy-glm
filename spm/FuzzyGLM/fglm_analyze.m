function out = fglm_analyze(Y, sess, TR, W, c, opt)
% FGLM_ANALYZE  Design, permutation thresholds and maps of the fuzzy GLM.
%
%   out = fglm_analyze(Y, sess, TR, W, c, opt)
%
%   Y     scans x voxels (percent signal change), runs one after another
%   sess  one element per run, with fields nscan, onsets and durations
%         (cell arrays with one vector per condition, in seconds)
%   TR    repetition time (s)
%   W     nuisance regressors, block diagonal over runs, with constants
%   c     contrast over the regressors, ordered run by run and condition by
%         condition as in SPM (every condition of every run has its own
%         amplitude; all of them share the shape of the voxel)
%   opt   options (fglm_options)
%
%   With opt.n_perm > 0 the trial labels are permuted within each run and
%   the whole procedure is rerun; the thresholds of the method and of the
%   canonical GLM are the (1 - p_voxel) quantiles of their null statistics.
%   The canonical threshold is used for necessity, possibility and
%   out.class: 1 shape-robust, 2 shape-sensitive, 3 possible omission.

if nargin < 6
    opt = struct();
end
opt = fglm_options(opt);
dt = TR / opt.microtime;
n_h = round(opt.len_h / dt) + 1;
t_h = (0:n_h - 1)' * dt;
if isempty(opt.hrf_every)
    opt.hrf_every = max(1, round(opt.hrf_step / dt));
end
nscan = [sess.nscan];
if size(Y, 1) ~= sum(nscan)
    error('fglm:scans', 'Y has %d scans and the runs %d.', size(Y, 1), sum(nscan));
end
U = build_design(sess, {}, TR, t_h, opt.slice_ref);
opt.run_lengths = nscan;
if opt.whiten && isempty(opt.rho)
    opt.rho = fglm_estimate_rho(Y, U, W, fglm_gamma_hrf(t_h, 5), opt.batch);
end

df = sum(nscan) - rank(W) - numel(U);
thr_method = fglm_tinv_upper(opt.p_voxel, df);
thr_canonical = thr_method;
null = [];
null_canonical = [];
if opt.n_perm > 0
    [null, null_canonical] = permutation_null(Y, sess, TR, W, c, t_h, opt);
    thr_method = fglm_quantile(double(null), 1 - opt.p_voxel);
    thr_canonical = fglm_quantile(double(null_canonical), 1 - opt.p_voxel);
end

opt.threshold = thr_canonical;
out = fglm_fit(Y, U, W, t_h, c, opt);
out.threshold_method = thr_method;
out.threshold_canonical = thr_canonical;
out.null = null;
out.null_canonical = null_canonical;
out.n_perm = opt.n_perm;

detected = out.t_canonical > thr_canonical;
out.class = zeros(numel(opt.cut_levels), size(Y, 2));
for i = 1:numel(opt.cut_levels)
    out.class(i, detected & out.tL(i, :) > thr_canonical) = 1;
    out.class(i, detected & out.tL(i, :) <= thr_canonical) = 2;
    out.class(i, ~detected & out.tU(i, :) > thr_canonical) = 3;
end
end


function [null, null_canonical] = permutation_null(Y, sess, TR, W, c, t_h, opt)
labels = cell(1, numel(sess));
for s = 1:numel(sess)
    n_events = cellfun(@numel, sess(s).onsets);
    labels{s} = repelem(0:numel(n_events) - 1, n_events);
end
if isempty(opt.perms)
    rng(opt.seed, 'twister');
end
null = zeros(opt.n_perm, size(Y, 2), 'single');
null_canonical = null;
opt.minimal = true;
for b = 1:opt.n_perm
    perm = cell(1, numel(sess));
    for s = 1:numel(sess)
        if isempty(opt.perms)
            perm{s} = labels{s}(randperm(numel(labels{s})));
        else
            perm{s} = opt.perms(b, :);        % single run, given by the caller
        end
    end
    U = build_design(sess, perm, TR, t_h, opt.slice_ref);
    res = fglm_fit(Y, U, W, t_h, c, opt);
    null(b, :) = res.t;
    null_canonical(b, :) = res.t_canonical;
    if opt.verbose
        fprintf('fglm: permutation %d/%d\n', b, opt.n_perm);
    end
end
end


function U = build_design(sess, perm, TR, t_h, slice_ref)
% One operator per run and condition, zero outside its run. perm{s}, when
% given, replaces the trial labels of run s (0-based condition numbers).
T = sum([sess.nscan]);
n_h = numel(t_h);
dt = t_h(2) - t_h(1);
U = {};
first = 0;
for s = 1:numel(sess)
    n = sess(s).nscan;
    ncond = numel(sess(s).onsets);
    onsets = cell2mat(cellfun(@(x) x(:), sess(s).onsets(:), 'UniformOutput', false));
    durations = cell2mat(cellfun(@(x) x(:), sess(s).durations(:), 'UniformOutput', false));
    labels = repelem((0:ncond - 1)', cellfun(@numel, sess(s).onsets(:)));
    if ~isempty(perm)
        labels = perm{s}(:);
    end
    for i = 1:ncond
        k = labels == i - 1;
        Ui = zeros(T, n_h);
        Ui(first + (1:n), :) = fglm_event_conv(onsets(k), durations(k), TR, n, n_h, dt, slice_ref * TR);
        U{end + 1} = Ui; %#ok<AGROW>
    end
    first = first + n;
end
end
