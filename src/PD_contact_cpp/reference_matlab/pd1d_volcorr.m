function fac = pd1d_volcorr(L0, delta, radij)
% fraction of the end cell inside the horizon

fac = (delta + radij - L0) / (2 * radij);
fac(L0 <= delta - radij) = 1.0;
fac(L0 >  delta + radij) = 0.0;
fac = min(1.0, max(0.0, fac));

end
