function [sigma_u, G0] = pd1d_draw_props(p, X, dx, delta, L)
% random strength and Gc at the nodes (correlated fields)

het  = p.material.het;
mu_s = p.material.sigma_u;
mu_g = p.material.G0;

X = X(:);
if ~het.on  % homogeneous
    sigma_u = mu_s * ones(numel(X), 1);
    G0      = mu_g * ones(numel(X), 1);
    return
end

% own random stream, set by the seed
rs = RandStream('mt19937ar', 'Seed', het.seed);

% correlation length, default E*Gc/sigma^2
if isfield(het, 'corr_len') && ~isempty(het.corr_len)
    Lc = het.corr_len;
else
    Lc = p.material.E * p.material.G0 / p.material.sigma_u^2;
end

% two independent fields, scaled to mean and SD
z1 = corr_normal(rs, X, Lc, dx, delta, L);
z2 = corr_normal(rs, X, Lc, dx, delta, L);

sd_s = pick_sd(het.sd_sigma_u, het.cv_sigma_u, mu_s);
sd_g = pick_sd(het.sd_G0,      het.cv_G0,      mu_g);

sigma_u = marginal(het, mu_s, sd_s, z1);
G0      = marginal(het, mu_g, sd_g, z2);

% keep positive
sigma_u = max(sigma_u, het.min_frac * mu_s);
G0      = max(G0,      het.min_frac * mu_g);

end

function z = corr_normal(rs, X, Lc, dx, delta, L)
% unit normal field with correlation length Lc, at X
N = numel(X);
if Lc <= 0 || Lc < dx
    z = randn(rs, N, 1);
    return
end

% white noise on a fixed grid, Gaussian smoothing, interpolation
dref = Lc / 8;
pad  = max(8 * Lc, 4 * delta);
xr   = (-pad) : dref : (L + pad);
zr   = randn(rs, numel(xr), 1);

ns = Lc / dref;
h  = ceil(3 * ns);
k  = exp(-0.5 * ((-h:h) / ns).^2);
k  = k(:) / sum(k);

M    = numel(zr);
base = (1:M)';
zs   = zeros(M, 1);
for q = -h:h
    zs = zs + k(q + h + 1) * zr(min(max(base + q, 1), M));
end
zs = zs / sqrt(sum(k.^2));

z = interp1(xr(:), zs, X, 'linear', 'extrap');
end

function v = marginal(het, mu, sd, z)
% normal field to the chosen distribution
switch lower(het.dist)
    case 'normal'
        v = mu + sd * z;

    case 'lognormal'
        sig = sqrt(log(1 + (sd / mu)^2));
        lam = log(mu) - 0.5 * sig^2;
        v   = exp(lam + sig * z);

    case 'weibull'
        k   = het.weibull_m;
        lam = mu / gamma(1 + 1 / k);
        uu  = 0.5 * erfc(-z / sqrt(2));
        uu  = min(max(uu, realmin), 1 - eps);
        v   = lam * (-log(uu)).^(1 / k);

    otherwise
        error('pd1d:het', 'Unknown heterogeneity distribution "%s".', het.dist);
end
end

function sd = pick_sd(sd_abs, cv, mu)
% absolute SD if given, else CV*mean
if ~isempty(sd_abs)
    sd = sd_abs;
else
    sd = cv * mu;
end
end
