function out = fglm_spm(job, contrast, extra)
% FGLM_SPM  Fuzzy GLM of a first-level SPM model.
%
%   out = fglm_spm(job)                      batch structure of tbx_cfg_fglm
%   out = fglm_spm(spmmat, contrast, extra)  extra: struct with any job field
%
%   Job fields (defaults in brackets)
%     spmmat    path of SPM.mat
%     contrast  number of a T contrast of the Contrast Manager [1], or a
%               vector with one weight per condition and session
%     ttp       time-to-peak grid in s [2:0.5:10]
%     disp      dispersion grid [0.8 1 1.2]
%     alpha     level of the cut and class images [0.5]
%     nperm     label permutations, 0 for nominal thresholds [20]
%     pvox      voxelwise level [0.001]
%     sign      restrict to shapes with a positive contrast [0]
%     hrfcuts   also write the cut of the fuzzy HRF, about every second [0]
%     outdir    output folder [<folder of SPM.mat>/fglm]
%
%   From SPM.mat the function takes the scans, the onsets and durations,
%   the user regressors, the high-pass cutoff, the TR, the microtime
%   resolution and onset (the HRF is sampled every TR/fmri_t and the scans
%   are read at fmri_t0) and, if the model was estimated, mask.nii. The HRF basis, the filtered
%   design and the ReML whitening of SPM are not used: the method has its
%   own candidate shapes, DCT set and AR(1) whitening, as in the Python
%   package. Parametric modulators are ignored.
%
%   The images (NaN outside the mask) are listed in README.md. The folder
%   also gets fglm_results.mat and fglm_summary.json.

if ~isstruct(job)
    job = struct('spmmat', job);
    if nargin > 1
        job.contrast = contrast;
    end
    if nargin > 2
        names = fieldnames(extra);
        for i = 1:numel(names)
            job.(names{i}) = extra.(names{i});
        end
    end
end
job = fill_defaults(job);
started = tic;

load(job.spmmat, 'SPM');
swd = fileparts(job.spmmat);
outdir = job.outdir;
if isempty(outdir)
    outdir = fullfile(swd, 'fglm');
end
if ~exist(outdir, 'dir')
    mkdir(outdir);
end

[sess, W, cols, names] = read_design(SPM);
[c, cname] = read_contrast(SPM, job.contrast, cols, names);
[Y, mask, V0] = read_data(SPM, swd, sess);
fprintf('fglm: %d scans, %d sessions, %d voxels, %d conditions, contrast %s\n', ...
    size(Y, 1), numel(sess), size(Y, 2), numel(c), mat2str(c'));

opt = struct( ...
    'ttp_grid', job.ttp, ...
    'disp_grid', job.disp, ...
    'cut_levels', job.alpha, ...
    'n_perm', job.nperm, ...
    'p_voxel', job.pvox, ...
    'sign_restrict', logical(job.sign), ...
    'hrf_cuts', logical(job.hrfcuts), ...
    'microtime', SPM.xBF.T, ...
    'slice_ref', SPM.xBF.T0 / SPM.xBF.T, ...
    'len_h', job.len_h);
res = fglm_analyze(Y, sess, SPM.xY.RT, W, c, opt);

files = write_maps(res, job, V0, mask, outdir);

labels = res.class(1, :);
S = struct();
S.spmmat = job.spmmat;
S.contrast_name = cname;
S.contrast = c';
S.conditions = names;
S.TR = SPM.xY.RT;
S.scans = size(Y, 1);
S.voxels = size(Y, 2);
S.df = res.df;
S.rho = res.rho;
S.n_candidates = res.n_candidates;
S.n_perm = job.nperm;
S.p_voxel = job.pvox;
S.threshold_method = res.threshold_method;
S.threshold_canonical = res.threshold_canonical;
S.alpha = job.alpha;
S.n_detect_method = sum(res.t > res.threshold_method);
S.n_detect_canonical = sum(res.t_canonical > res.threshold_canonical);
S.n_shape_robust = sum(labels == 1);
S.n_shape_sensitive = sum(labels == 2);
S.n_possible_omission = sum(labels == 3);
S.frac_inadequate = mean(res.inadequate);
S.sign_restrict = logical(job.sign);
S.seconds = toc(started);

fglm = rmfield(res, {'null', 'null_canonical'}); %#ok<NASGU>
save(fullfile(outdir, 'fglm_results.mat'), 'S', 'fglm', '-v7');
try
    spm_jsonwrite(fullfile(outdir, 'fglm_summary.json'), S, struct('indent', ' '));
catch
    % spm_jsonwrite is missing in old SPM12 releases; the .mat file has the same summary.
end
fprintf(['fglm: thresholds %.3f (method) and %.3f (canonical); %d / %d voxels detected; ' ...
    '%d shape-robust, %d shape-sensitive, %d possible omissions. %.0f s\n'], ...
    S.threshold_method, S.threshold_canonical, S.n_detect_method, S.n_detect_canonical, ...
    S.n_shape_robust, S.n_shape_sensitive, S.n_possible_omission, S.seconds);
out = struct('files', {files}, 'summary', S);
end


function job = fill_defaults(job)
defaults = struct('contrast', 1, 'ttp', 2:0.5:10, 'disp', [0.8 1 1.2], 'alpha', 0.5, ...
    'nperm', 20, 'pvox', 1e-3, 'sign', 0, 'hrfcuts', 0, 'outdir', '', 'len_h', 32);
names = fieldnames(defaults);
for i = 1:numel(names)
    if ~isfield(job, names{i}) || isempty(job.(names{i}))
        job.(names{i}) = defaults.(names{i});
    end
end
% The batch system passes files as cell arrays and the contrast as the
% chosen branch (.index or .vector).
if iscell(job.spmmat)
    job.spmmat = job.spmmat{1};
end
if iscell(job.outdir)
    job.outdir = char(job.outdir{:});
end
if isstruct(job.contrast)
    branch = fieldnames(job.contrast);
    job.contrast = job.contrast.(branch{1});
end
end


function [sess, W, cols, names] = read_design(SPM)
% Onsets and durations in seconds, nuisance regressors, and the column of
% SPM's design that holds the first basis function of every condition.
TR = SPM.xY.RT;
if strcmpi(SPM.xBF.UNITS, 'scans')
    to_seconds = TR;
else
    to_seconds = 1;
end
sess = struct('nscan', {}, 'onsets', {}, 'durations', {});
names = {};
cols = [];
blocks = cell(1, numel(SPM.Sess));
for s = 1:numel(SPM.Sess)
    Sx = SPM.Sess(s);
    sess(s).nscan = numel(Sx.row);
    for i = 1:numel(Sx.U)
        onsets = Sx.U(i).ons(:) * to_seconds;
        durations = Sx.U(i).dur(:) * to_seconds;
        if isscalar(durations)
            durations = repmat(durations, size(onsets));
        end
        sess(s).onsets{i} = onsets;
        sess(s).durations{i} = durations;
        names{end + 1} = sprintf('Sn(%d) %s', s, Sx.U(i).name{1}); %#ok<AGROW>
        cols(end + 1) = Sx.col(Sx.Fc(i).i(1)); %#ok<AGROW>
        if isfield(Sx.U(i), 'P') && ~isempty(Sx.U(i).P) && ~strcmpi(Sx.U(i).P(1).name, 'none')
            warning('fglm:pmod', 'Parametric modulators of "%s" are ignored.', Sx.U(i).name{1});
        end
    end
    cutoff = 128;
    if isfield(SPM.xX, 'K') && numel(SPM.xX.K) >= s && isfield(SPM.xX.K(s), 'HParam')
        cutoff = SPM.xX.K(s).HParam;
    end
    C = Sx.C.C;
    if ~isempty(C)
        C = C - mean(C, 1);
    end
    blocks{s} = [fglm_dct(sess(s).nscan, TR, cutoff), C];
end
W = blkdiag(blocks{:});
end


function [c, cname] = read_contrast(SPM, contrast, cols, names)
p = numel(cols);
c = contrast(:);
cname = 'user vector';
if isscalar(c) && p > 1
    k = c;
    if ~isfield(SPM, 'xCon') || numel(SPM.xCon) < k
        error('fglm:contrast', 'SPM.mat has no contrast %d; give a weight vector instead.', k);
    end
    if ~strcmp(SPM.xCon(k).STAT, 'T')
        error('fglm:contrast', 'Contrast %d is not a T contrast.', k);
    end
    cname = SPM.xCon(k).name;
    c = SPM.xCon(k).c(cols);
end
if numel(c) ~= p
    error('fglm:contrast', 'The contrast needs %d weights (%s).', p, strjoin(names, ', '));
end
if all(c == 0)
    error('fglm:contrast', 'The contrast has no weight on the conditions.');
end
end


function [Y, mask, V0] = read_data(SPM, swd, sess)
% In-mask time series in percent signal change, run by run.
VY = SPM.xY.VY;
if ~exist(VY(1).fname, 'file')
    if ~isfield(SPM.xY, 'P')
        error('fglm:data', 'Scans not found: %s', VY(1).fname);
    end
    VY = spm_vol(SPM.xY.P);
end
V0 = VY(1);
dim = V0.dim(1:3);
mask_file = fullfile(swd, 'mask.nii');
if exist(mask_file, 'file')
    mask = spm_read_vols(spm_vol(mask_file)) > 0;
else
    % Model not estimated: keep voxels brighter than 40% of the mean.
    avg = zeros(dim);
    for k = 1:numel(VY)
        avg = avg + spm_read_vols(VY(k));
    end
    avg = avg / numel(VY);
    mask = avg > 0.4 * mean(avg(avg > 0));
end
[i, j, k] = ind2sub(dim, find(mask));
Y = double(spm_get_data(VY, [i j k]'));
first = 0;
for s = 1:numel(sess)
    rows = first + (1:sess(s).nscan);
    m = mean(Y(rows, :), 1);
    Y(rows, :) = 100 * (Y(rows, :) - m) ./ max(abs(m), 1e-6);
    first = first + sess(s).nscan;
end
end


function files = write_maps(res, job, V0, mask, outdir)
a = num2str(job.alpha);
maps = {
    'fglm_t',          res.t
    'fglm_amp',        res.amp
    'fglm_detect',     double(res.t > res.threshold_method)
    'canonical_t',     res.t_canonical
    'canonical_amp',   res.amp_canonical
    'modal_t',         res.t_modal
    'mode_ttp',        res.ttp_mode
    'mode_disp',       res.disp_mode
    'inadequate',      double(res.inadequate)
    'necessity',       res.necessity
    'possibility',     res.possibility
    ['tL_a' a],        res.tL(1, :)
    ['tU_a' a],        res.tU(1, :)
    ['ampL_a' a],      res.ampL(1, :)
    ['ampU_a' a],      res.ampU(1, :)
    ['class_a' a],     res.class(1, :)
    };
files = cell(0, 1);
for i = 1:size(maps, 1)
    fname = fullfile(outdir, [maps{i, 1} '.nii']);
    files{end + 1, 1} = write_map(V0, mask, maps{i, 2}, fname, maps{i, 1}); %#ok<AGROW>
end
if job.hrfcuts
    % One 4D image per bound; volume n is the peristimulus time res.t_hrf(n).
    for bound = {'hrfL', 'hrfU'}
        fname = fullfile(outdir, sprintf('%s_a%s.nii', bound{1}, a));
        cut = res.(bound{1})(:, :, 1);
        for n = 1:size(cut, 1)
            descrip = sprintf('%s alpha %s t=%.3gs', bound{1}, a, res.t_hrf(n));
            write_map(V0, mask, cut(n, :), fname, descrip, n);
        end
        files{end + 1, 1} = fname; %#ok<AGROW>
    end
end
end


function fname = write_map(V0, mask, values, fname, descrip, volume)
% Write one 3D image, or volume number 'volume' of a 4D image.
if nargin < 6
    volume = 1;
end
vol = nan(size(mask));
vol(mask) = values;
V = struct('fname', fname, 'dim', V0.dim(1:3), 'mat', V0.mat, 'n', [volume 1], ...
    'dt', [spm_type('float32') spm_platform('bigend')], 'pinfo', [1; 0; 0], ...
    'descrip', ['fglm: ' descrip]);
spm_write_vol(V, vol);
end
