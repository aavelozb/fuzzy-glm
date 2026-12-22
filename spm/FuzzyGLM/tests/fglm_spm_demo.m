function fglm_spm_demo(workdir, nperm)
% FGLM_SPM_DEMO  End-to-end demo of the toolbox on simulated images, through SPM12.
%
%   fglm_spm_demo(workdir, nperm)
%
%   1. Simulates a 4D run (24 x 24 x 12 voxels, 180 scans, TR = 2 s) with a
%      GO/STOP event design; a spherical cluster responds to STOP > GO with
%      a delayed HRF (time-to-peak 8 s) and a second one with the canonical
%      HRF. Writes sim_bold.nii, events.tsv and rp.txt (fake motion).
%   2. Specifies and estimates the first-level model in SPM (canonical HRF,
%      motion regressors, 128 s high-pass) and defines the contrast STOP > GO.
%   3. Runs the Fuzzy GLM batch on that SPM.mat (contrast index 1).
%
%   workdir defaults to a new folder in tempdir; nperm defaults to 5.

if nargin < 1 || isempty(workdir), workdir = fullfile(tempdir, 'fglm_spm_demo'); end
if nargin < 2 || isempty(nperm), nperm = 5; end
if ~exist(workdir, 'dir'), mkdir(workdir); end
spm('defaults', 'fmri');
spm_jobman('initcfg');
here = fileparts(fileparts(mfilename('fullpath')));
addpath(here);

% ---- 1. simulated run ----
rng(3, 'twister');
TR = 2;
T = 180;
dim = [24 24 12];
on = sort(6 + 3 * randperm(floor((T * TR - 40) / 3), 60))' + 0.3;
lab = rand(60, 1) < 0.35;                         % STOP = 1, GO = 0
ons = {on(~lab), on(lab)};
dur = {zeros(sum(~lab), 1), zeros(sum(lab), 1)};
dt = TR / 16;                                      % SPM microtime grid
n_h = round(32 / dt) + 1;
t_h = (0:n_h - 1)' * dt;
Ug = fglm_event_conv(ons{1}, dur{1}, TR, T, n_h, dt);
Us = fglm_event_conv(ons{2}, dur{2}, TR, T, n_h, dt);
[x, y, z] = ndgrid(1:dim(1), 1:dim(2), 1:dim(3));
brain = ((x - 12.5) / 11) .^ 2 + ((y - 12.5) / 11) .^ 2 + ((z - 6.5) / 5.5) .^ 2 <= 1;
late = (x - 8) .^ 2 + (y - 9) .^ 2 + (z - 6) .^ 2 <= 9;
can = (x - 17) .^ 2 + (y - 16) .^ 2 + (z - 7) .^ 2 <= 9;
rp = cumsum(0.02 * randn(T, 6));
data = zeros([dim T]);
sig_late = Us * fglm_gamma_hrf(t_h, 8) * 1.2 - Ug * fglm_gamma_hrf(t_h, 8) * 0.3;
sig_can = Us * fglm_gamma_hrf(t_h, 5) * 1.2 - Ug * fglm_gamma_hrf(t_h, 5) * 0.3;
innov = randn([dim T]);
e = zeros([dim T]);
e(:, :, :, 1) = innov(:, :, :, 1);
for t = 2:T                                       % AR(1) noise
    e(:, :, :, t) = 0.3 * e(:, :, :, t - 1) + innov(:, :, :, t);
end
mot = rp * randn(6, 1);
for t = 1:T
    v = 1000 + 10 * e(:, :, :, t) + 5 * mot(t) + 10 * (late * sig_late(t) + can * sig_can(t));
    data(:, :, :, t) = v .* brain;
end
fbold = fullfile(workdir, 'sim_bold.nii');
mat = diag([3 3 3 1]);
mat(1:3, 4) = -[37.5; 37.5; 19.5];
N = nifti;
N.dat = file_array(fbold, [dim T], 'float32-le', 0, 1, 0);
N.mat = mat;
N.mat0 = mat;
N.descrip = 'fglm demo';
create(N);
N.dat(:, :, :, :) = data;
save(fullfile(workdir, 'rp.txt'), 'rp', '-ascii');
fid = fopen(fullfile(workdir, 'events.tsv'), 'w');
fprintf(fid, 'onset\tduration\ttrial_type\n');
[~, order] = sort(on);
names = {'GO', 'STOP'};
for k = order', fprintf(fid, '%.4f\t%.1f\t%s\n', on(k), 0, names{lab(k) + 1}); end
fclose(fid);
fprintf('Simulated run written in %s\n', workdir);

% ---- 2. SPM first-level model ----
glmdir = fullfile(workdir, 'glm');
if exist(fullfile(glmdir, 'SPM.mat'), 'file'), delete(fullfile(glmdir, 'SPM.mat')); end
if ~exist(glmdir, 'dir'), mkdir(glmdir); end
clear matlabbatch
matlabbatch{1}.spm.stats.fmri_spec.dir = {glmdir};
matlabbatch{1}.spm.stats.fmri_spec.timing.units = 'secs';
matlabbatch{1}.spm.stats.fmri_spec.timing.RT = TR;
matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t = 16;
matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t0 = 8;
matlabbatch{1}.spm.stats.fmri_spec.sess.scans = cellstr(spm_select('ExtFPList', workdir, '^sim_bold\.nii$', 1:T));
for i = 1:2
    matlabbatch{1}.spm.stats.fmri_spec.sess.cond(i).name = names{i};
    matlabbatch{1}.spm.stats.fmri_spec.sess.cond(i).onset = ons{i};
    matlabbatch{1}.spm.stats.fmri_spec.sess.cond(i).duration = 0;
    matlabbatch{1}.spm.stats.fmri_spec.sess.cond(i).tmod = 0;
    matlabbatch{1}.spm.stats.fmri_spec.sess.cond(i).pmod = struct('name', {}, 'param', {}, 'poly', {});
    matlabbatch{1}.spm.stats.fmri_spec.sess.cond(i).orth = 1;
end
matlabbatch{1}.spm.stats.fmri_spec.sess.multi = {''};
matlabbatch{1}.spm.stats.fmri_spec.sess.regress = struct('name', {}, 'val', {});
matlabbatch{1}.spm.stats.fmri_spec.sess.multi_reg = {fullfile(workdir, 'rp.txt')};
matlabbatch{1}.spm.stats.fmri_spec.sess.hpf = 128;
matlabbatch{1}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0];
matlabbatch{1}.spm.stats.fmri_spec.volt = 1;
matlabbatch{1}.spm.stats.fmri_spec.global = 'None';
matlabbatch{1}.spm.stats.fmri_spec.mthresh = 0.8;
matlabbatch{1}.spm.stats.fmri_spec.cvi = 'AR(1)';
matlabbatch{2}.spm.stats.fmri_est.spmmat = {fullfile(glmdir, 'SPM.mat')};
matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;
matlabbatch{3}.spm.stats.con.spmmat = {fullfile(glmdir, 'SPM.mat')};
matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = 'STOP > GO';
matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = [-1 1];
matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
matlabbatch{3}.spm.stats.con.delete = 1;
spm_jobman('run', matlabbatch);

% ---- 3. Fuzzy GLM through the SPM batch ----
clear matlabbatch
matlabbatch{1}.spm.tools.fglm.spmmat = {fullfile(glmdir, 'SPM.mat')};
matlabbatch{1}.spm.tools.fglm.contrast.index = 1;
matlabbatch{1}.spm.tools.fglm.nperm = nperm;
matlabbatch{1}.spm.tools.fglm.hrfcuts = 1;
spm_jobman('run', matlabbatch);

ttp = spm_read_vols(spm_vol(fullfile(glmdir, 'fglm', 'mode_ttp.nii')));
fprintf('Median most possible time-to-peak: %.1f s in the delayed cluster (true 8 s), %.1f s in the canonical one (true 5 s)\n', ...
    median(ttp(late)), median(ttp(can)));
end
