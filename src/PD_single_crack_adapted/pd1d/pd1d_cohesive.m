function out = pd1d_cohesive(p, delta, s0, sc, cb, area, Kgeo)
% peak stress and fracture energy that the bond law actually gives

E = p.material.E;
s = linspace(0, sc, 200001)';
beta = pd1d_beta(p, s, s0, sc);

% stress-stretch curve
sig = E * s .* beta;
[out.sigma_peak, ip] = max(sig);
out.s_peak = s(ip);

% delivered fracture energy
dbeta = [0; diff(beta) ./ diff(s)];
if nargin < 5 || isempty(cb)
    n = p.kernel.n;
    kap = (3 - n);
    if strcmpi(p.kernel.profile, 'conical'), kap = (4 - n) * (3 - n); end
    area = 1; cb = kap * E / (area * delta^(3 - n));
end
if nargin < 7 || isempty(Kgeo), Kgeo = pd1d_gfactor(p, delta); end
out.G_eff = 0.5 * cb * area * Kgeo * trapz(s, s.^2 .* (-dbeta));

out.s0 = s0;
out.sc = sc;
end
