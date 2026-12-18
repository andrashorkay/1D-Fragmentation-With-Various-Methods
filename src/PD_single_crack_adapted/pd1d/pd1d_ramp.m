function [r, R] = pd1d_ramp(t, T)
% smooth start: velocity factor r and its integral R, ramp time T

if T <= 0  % no ramp
    r = 1.0;
    R = t;
elseif t < T  % raised cosine
    r = 0.5 * (1 - cos(pi * t / T));
    R = 0.5 * t - (T / (2 * pi)) * sin(pi * t / T);
else
    r = 1.0;
    R = t - 0.5 * T;
end

end
