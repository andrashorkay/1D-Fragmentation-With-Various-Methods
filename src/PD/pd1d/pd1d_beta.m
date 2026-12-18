function beta = pd1d_beta(p, smax, s0, sc)
% damage factor from the max stretch (1 intact, 0 broken)

if ~isfield(p.damage, 'law') || isempty(p.damage.law)
    law = 'triangular';
else
    law = lower(p.damage.law);
end

switch law
    case 'triangular'  % linear softening from s0 to sc
        beta = ones(size(smax));
        if isscalar(s0), s0v = s0 * ones(size(smax)); else, s0v = s0; end
        if isscalar(sc), scv = sc * ones(size(smax)); else, scv = sc; end
        k = smax > s0v;
        beta(k) = s0v(k) .* (scv(k) - smax(k)) ./ (smax(k) .* (scv(k) - s0v(k)));

    case 'secant_quadratic'  % old law, not used
        beta = (sc - smax) ./ (sc - s0);

    otherwise
        error('pd1d:law', 'Unknown damage law "%s".', law);
end

beta = min(1.0, max(0.0, beta));  % keep in [0, 1]
end
