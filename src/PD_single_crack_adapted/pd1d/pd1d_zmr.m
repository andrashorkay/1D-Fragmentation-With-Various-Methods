function out = pd1d_zmr(p, edot)
% Zhou-Molinari-Ramesh (2006) scales and fragment size

E   = p.material.E;
rho = p.material.rho;
sgc = p.material.sigma_u;
Gc  = p.material.G0;
c   = sqrt(E / rho);

% characteristic time, strain rate and size
out.c     = c;
out.t0    = E * Gc / (c * sgc^2);
out.edot0 = c * sgc^3 / (E^2 * Gc);
out.s0    = E * Gc / sgc^2;

% fragment size at the given rates (their eq. 29a), and Grady
if nargin > 1 && ~isempty(edot)
    r = edot(:) ./ out.edot0;
    out.edot  = edot(:);
    out.edotn = r;
    out.s     = out.s0 * 4.5 ./ (1 + 0.77 * r.^(1/4) + 5.4 * r.^(3/4));
    out.nfrag = p.geom.L ./ out.s;
    out.grady = (24 * Gc ./ (rho * edot(:).^2)).^(1/3);
end
end
