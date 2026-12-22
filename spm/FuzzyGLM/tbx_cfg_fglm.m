function fglm = tbx_cfg_fglm
% TBX_CFG_FGLM  SPM batch configuration of the Fuzzy GLM toolbox (SPM > Tools > Fuzzy GLM).

if ~isdeployed, addpath(fileparts(mfilename('fullpath'))); end

spmmat         = cfg_files;
spmmat.tag     = 'spmmat';
spmmat.name    = 'Select SPM.mat';
spmmat.help    = {'First-level model specified in SPM (fMRI model specification). If it was estimated, its mask.nii and contrasts are reused.'};
spmmat.filter  = 'mat';
spmmat.ufilter = '^SPM\.mat$';
spmmat.num     = [1 1];

cindex         = cfg_entry;
cindex.tag     = 'index';
cindex.name    = 'Index of an SPM contrast';
cindex.help    = {'Index of a T contrast defined in the Contrast Manager. Its weights on the first basis function of every condition are used.'};
cindex.strtype = 'n';
cindex.num     = [1 1];
cindex.val     = {1};

cvector        = cfg_entry;
cvector.tag    = 'vector';
cvector.name   = 'Contrast vector';
cvector.help   = {'One weight per condition and session, ordered session by session as in SPM (e.g. [-1 1] for GO and STOP of one session).'};
cvector.strtype = 'r';
cvector.num    = [1 Inf];

contrast        = cfg_choice;
contrast.tag    = 'contrast';
contrast.name   = 'Contrast';
contrast.values = {cindex, cvector};
contrast.val    = {cindex};

ttp         = cfg_entry;
ttp.tag     = 'ttp';
ttp.name    = 'Time-to-peak grid (s)';
ttp.help    = {'Times to peak of the two-gamma candidate shapes.'};
ttp.strtype = 'r';
ttp.num     = [1 Inf];
ttp.val     = {2:0.5:10};

dsp         = cfg_entry;
dsp.tag     = 'disp';
dsp.name    = 'Dispersion grid';
dsp.help    = {'Dispersion factors of the candidate shapes (1 = canonical width).'};
dsp.strtype = 'r';
dsp.num     = [1 Inf];
dsp.val     = {[0.8 1 1.2]};

alpha         = cfg_entry;
alpha.tag     = 'alpha';
alpha.name    = 'Level alpha of the cut maps';
alpha.help    = {'Level of the alpha-cuts written as images and of the shape-robust / shape-sensitive / possible-omission classification.'};
alpha.strtype = 'r';
alpha.num     = [1 1];
alpha.val     = {0.5};

nperm         = cfg_entry;
nperm.tag     = 'nperm';
nperm.name    = 'Label permutations';
nperm.help    = {'Number of permutations of the trial labels used to calibrate the thresholds (the complete procedure is rerun on every permuted design). Needs at least two conditions. 0 uses the nominal Student threshold.'};
nperm.strtype = 'w';
nperm.num     = [1 1];
nperm.val     = {20};

pvox         = cfg_entry;
pvox.tag     = 'pvox';
pvox.name    = 'Voxelwise level';
pvox.help    = {'Uncorrected voxelwise level of the thresholds.'};
pvox.strtype = 'r';
pvox.num     = [1 1];
pvox.val     = {0.001};

sgn        = cfg_menu;
sgn.tag    = 'sign';
sgn.name   = 'Restrict to positive contrast';
sgn.help   = {'Restrict the possibility distribution to the shapes with a positive contrast estimate (Remark 1 of the paper; useful for block designs).'};
sgn.labels = {'No', 'Yes'};
sgn.values = {0, 1};
sgn.val    = {0};

hrfcuts        = cfg_menu;
hrfcuts.tag    = 'hrfcuts';
hrfcuts.name   = 'Write fuzzy HRF cut';
hrfcuts.help   = {'Also write the lower and upper alpha-cut of the fuzzy HRF as two 4D images, with one volume about every second of peristimulus time.'};
hrfcuts.labels = {'No', 'Yes'};
hrfcuts.values = {0, 1};
hrfcuts.val    = {0};

outdir         = cfg_files;
outdir.tag     = 'outdir';
outdir.name    = 'Output directory';
outdir.help    = {'Leave empty to write into <directory of SPM.mat>/fglm.'};
outdir.filter  = 'dir';
outdir.ufilter = '.*';
outdir.num     = [0 1];
outdir.val     = {{''}};

fglm         = cfg_exbranch;
fglm.tag     = 'fglm';
fglm.name    = 'Fuzzy GLM';
fglm.val     = {spmmat, contrast, ttp, dsp, alpha, nperm, pvox, sgn, hrfcuts, outdir};
fglm.help    = {'Possibilistic fuzzy GLM with a data-driven fuzzy HRF calibrated by Lagrange multiplier tests.', ...
    'For every voxel, an LM sweep over a family of two-gamma shapes gives a possibility distribution of the response shape; its alpha-cuts define the fuzzy HRF, the fuzzy amplitude and the fuzzy t statistic, the interactive alpha-cut least-squares estimate, and the necessity and possibility of activation.'};
fglm.prog    = @fglm_spm;
fglm.vout    = @vout_fglm;
end

function dep = vout_fglm(job) %#ok<INUSD>
dep            = cfg_dep;
dep.sname      = 'Fuzzy GLM images';
dep.src_output = substruct('.', 'files');
dep.tgt_spec   = cfg_findspec({{'filter', 'image', 'strtype', 'e'}});
end
