function [H, G] = fglm_candidate_family(t, ttp_grid, disp_grid)
% FGLM_CANDIDATE_FAMILY  Grid of two-gamma candidate shapes.
%   [H, G] = fglm_candidate_family(t, ttp_grid, disp_grid)
%   H: M x n_h candidates (rows), G: M x d parameters (d = 1 with a single
%   dispersion, [ttp disp] otherwise). Dispersion is the outer loop, as in
%   the Python package.
if nargin < 3 || isempty(disp_grid), disp_grid = 1; end
nd = numel(disp_grid); np_ = numel(ttp_grid);
H = zeros(nd * np_, numel(t));
if nd == 1, G = zeros(np_, 1); else, G = zeros(nd * np_, 2); end
m = 0;
for d = disp_grid(:)'
    for p = ttp_grid(:)'
        m = m + 1;
        H(m, :) = fglm_gamma_hrf(t, p, d)';
        if nd == 1, G(m) = p; else, G(m, :) = [p d]; end
    end
end
