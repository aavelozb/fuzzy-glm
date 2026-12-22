function ok = fglm_selftest()
% FGLM_SELFTEST  Compare this implementation with the Python package.
%
%   tests/fglm_reference.mat holds a simulated run and the results of the
%   Python package on it (tests/make_reference.py). The analysis is rerun
%   here with the same permutations and every map is compared.

here = fileparts(mfilename('fullpath'));
ref = load(fullfile(here, 'tests', 'fglm_reference.mat'));
sess.nscan = size(ref.Y, 1);
sess.onsets = {ref.onsets{1}(:), ref.onsets{2}(:)};
sess.durations = {ref.durations{1}(:), ref.durations{2}(:)};

% Default settings, three fixed permutations.
opt = struct('n_perm', ref.n_perm, 'perms', ref.perms, 'hrf_cuts', true, 'verbose', false);
res = fglm_analyze(ref.Y, sess, ref.TR, ref.W, ref.c(:), opt);
checks = {
    'py_t',                    res.t
    'py_t_canonical',          res.t_canonical
    'py_amp',                  res.amp
    'py_amp_canonical',        res.amp_canonical
    'py_t_modal',              res.t_modal
    'py_ttp_mode',             res.ttp_mode
    'py_disp_mode',            res.disp_mode
    'py_inadequate',           res.inadequate
    'py_necessity',            res.necessity
    'py_possibility',          res.possibility
    'py_tL_05',                res.tL
    'py_tU_05',                res.tU
    'py_ampL_05',              res.ampL
    'py_ampU_05',              res.ampU
    'py_class_05',             res.class
    'py_hrfL_05',              res.hrfL
    'py_hrfU_05',              res.hrfU
    'py_t_hrf',                res.t_hrf
    'py_theta',                res.theta
    'py_rho',                  res.rho
    'py_df',                   res.df
    'py_null',                 res.null
    'py_threshold_method',     res.threshold_method
    'py_threshold_canonical',  res.threshold_canonical
    'py_threshold',            res.threshold
    'py_adequacy_threshold',   res.adequacy_threshold
    };

% Sign restriction, likelihood calibration, nominal thresholds.
opt = struct('n_perm', 0, 'sign_restrict', true, 'calibration', 'likelihood', 'verbose', false);
res = fglm_analyze(ref.Y, sess, ref.TR, ref.W, ref.c(:), opt);
checks = [checks; {
    'py2_t',            res.t
    'py2_t_modal',      res.t_modal
    'py2_necessity',    res.necessity
    'py2_possibility',  res.possibility
    'py2_ttp_mode',     res.ttp_mode
    'py2_inadequate',   res.inadequate
    'py2_threshold',    res.threshold
    }];

ok = true;
fprintf('%-24s %12s\n', 'result', 'max |diff|');
for i = 1:size(checks, 1)
    name = checks{i, 1};
    expected = double(ref.(name));
    actual = double(checks{i, 2});
    if numel(actual) ~= numel(expected)
        fprintf('%-24s size %s, expected %s\n', name, mat2str(size(actual)), mat2str(size(expected)));
        ok = false;
        continue
    end
    diff = max(abs(actual(:) - expected(:)));
    same = diff <= 1e-6 * max(1, max(abs(expected(:))));
    if same
        fprintf('%-24s %12.3g\n', name, diff);
    else
        fprintf('%-24s %12.3g   <-- differs\n', name, diff);
    end
    ok = ok && same;
end
if ok
    fprintf('fglm_selftest: all results agree with the Python package.\n');
else
    fprintf('fglm_selftest: some results differ.\n');
end
end
