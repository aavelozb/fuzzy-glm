function U = fglm_event_conv(onsets, durations, TR, T, n_h, dt, offset)
% FGLM_EVENT_CONV  Convolution operator of events with an HRF sampled every dt.
%
%   U = fglm_event_conv(onsets, durations, TR, T, n_h, dt, offset)
%
%   U (T x n_h) is such that U*h is the expected response to the events for
%   an HRF h sampled at 0, dt, ..., (n_h-1)*dt and linearly interpolated in
%   between. Every event is a box-car of unit area (a zero duration counts
%   as dt), and its integral against each hat function is computed exactly.
%   The scans are read at n*TR + offset. Defaults: dt = TR/16 and
%   offset = TR/2, the microtime grid and reference slice of SPM.
%   Same operator as fglm.design.microtime_conv_matrix in Python.

if nargin < 6 || isempty(dt)
    dt = TR / 16;
end
if nargin < 7 || isempty(offset)
    offset = TR / 2;
end
scan_t = (0:T - 1)' * TR + offset;
lags = (0:n_h - 1) * dt;
U = zeros(T, n_h);
for e = 1:numel(onsets)
    width = max(durations(e), dt);
    a = scan_t - onsets(e) - lags;
    U = U + (hat_integral(a, dt) - hat_integral(a - width, dt)) / width;
end
end


function F = hat_integral(x, dt)
% Integral from -Inf to x of the hat function of half-width dt centred at 0.
z = min(max(x / dt, -1), 1);
F = dt * (1 - 0.5 * (1 - z) .^ 2);
neg = z < 0;
F(neg) = dt * 0.5 * (1 + z(neg)) .^ 2;
end
