function m = pd1d_build(p)
% builds the model: nodes, bonds, bond properties, time step

% grid
L     = p.geom.L;
Nint  = round(p.geom.ndivx);
dx    = L / Nint;
radij = dx / 2;

if isfield(p.geom, 'delta') && ~isempty(p.geom.delta)
    delta = p.geom.delta;
else
    delta = p.geom.m_ratio * dx;
end
m_eff = delta / dx;

% ghost layers, one horizon deep at each end
kmax = floor((delta + radij) / dx + 1e-12);
nbnd = kmax;

Ntot = Nint + 2 * nbnd;
X    = ((1:Ntot)' - nbnd - 0.5) * dx;

% left ghosts, interior, right ghosts
idx.gl  = (1:nbnd)';
idx.int = (nbnd + 1 : nbnd + Nint)';
idx.gr  = (nbnd + Nint + 1 : Ntot)';
isGhost = true(Ntot, 1);
isGhost(idx.int) = false;

area = dx * dx;
vol  = area * dx;

% bond list: each pair within the horizon, stored once
nk = Ntot - (1:kmax);
Nb = sum(nk);
bi = zeros(Nb, 1);
bj = zeros(Nb, 1);
ptr = 0;
for k = 1:kmax
    n = Ntot - k;
    bi(ptr + (1:n)) = (1:n)';
    bj(ptr + (1:n)) = (1:n)' + k;
    ptr = ptr + n;
end

L0 = X(bj) - X(bi);

% partial volume at the horizon edge
vcmode = 'ramp';
if isfield(p.kernel, 'volcorr') && ~isempty(p.kernel.volcorr)
    vcmode = lower(p.kernel.volcorr);
end
switch vcmode
    case 'ramp', fac = pd1d_volcorr(L0, delta, radij);
    case 'hard', fac = double(L0 <= delta * (1 + 1e-12));
    otherwise, error('pd1d:volcorr','Unknown kernel.volcorr "%s".', vcmode);
end

% kernel shape
switch lower(p.kernel.profile)
    case 'constant'
        w = ones(Nb, 1);
    case 'conical'
        w = max(0, 1 - L0 / delta);
        w(L0 >= delta * (1 - 1e-12)) = 0;
    otherwise
        error('pd1d:kernel', 'Unknown kernel profile "%s".', p.kernel.profile);
end

% drop bonds with zero weight
keep = (fac > 0) & (w > 0);
% Traction-free right end: no interactions with right-side ghost particles.
if strcmpi(p.load.mode, 'fixedleft_free')
    keep = keep & (bj <= nbnd + Nint);
end
bi = bi(keep);  bj = bj(keep);  L0 = L0(keep);  fac = fac(keep);  w = w(keep);
Nb = numel(bi);

% micro-modulus
E = p.material.E;
n = p.kernel.n;
kc = E / (area * delta^(3 - n));
if strcmpi(p.kernel.profile, 'conical')
    cb = (4 - n) * (3 - n) * kc;
else
    cb = (3 - n) * kc;
end

% bond stiffness
cf = cb * w .* L0.^(1 - n) * vol .* fac;

% optional self-force term (off)
self_force = false;
if isfield(p.kernel, 'self_force') && ~isempty(p.kernel.self_force)
    self_force = p.kernel.self_force;
end
if self_force
    isNN = abs(L0 - dx) < 1e-9 * dx;
    cf(isNN) = cf(isNN) + 0.5 * cb * dx^(1 - n) * vol;
end

% modulus seen by a mid-bar node, rescaled to E
ib      = nbnd + round(Nint / 2);
touch   = (bi == ib) | (bj == ib);
E_eff   = 0.5 * sum(cf(touch) .* L0(touch));
E_ratio = E_eff / E;

if p.kernel.renormalize
    cb    = cb * (E / E_eff);
    cf    = cf * (E / E_eff);
    E_eff = E;
end

% bond energy U = ce*s^2, spring stiffness
ce  = 0.5 * cf .* L0 * vol;
kap = cf ./ L0;

% node strength and Gc; a bond takes the mean of its ends
[sig_u_nd, G0_nd] = pd1d_draw_props(p, X, dx, delta, L);
sig_u_b = 0.5 * (sig_u_nd(bi) + sig_u_nd(bj));
G0_b    = 0.5 * (G0_nd(bi)    + G0_nd(bj));

% Gc calibration: bonds crossing one plane store Gc*A
kshell   = round(L0 / dx);
[ku, ia] = unique(kshell);
Sce      = sum(double(ku) .* ce(ia));
Sce2     = sum(double(ku) .* ce(ia) ./ L0(ia));
Sce3     = sum(double(ku) .* sqrt(max(ce(ia), 0)));
Kgeo     = 2 * Sce / (cb * area^2);
switch lower(p.damage.gc_relation)
    case 'exact1d'
        Q_target = G0_b * area / Sce;
    case 'legacy56'
        Q_target = (5.0/6.0) * G0_b / (E * delta);
    otherwise
        error('pd1d:gc', 'Unknown gc_relation "%s".', p.damage.gc_relation);
end

% elastic limit s0 and critical stretch sc
switch lower(getfielddef(p.damage, 's0_rule', 'sigma_u'))
    case 'sigma_u'
        s0_b = sig_u_b / E;
    case 'half_sigma_u'
        s0_b = sig_u_b / (2 * E);
    otherwise
        error('pd1d:s0rule', 'Unknown s0_rule "%s".', p.damage.s0_rule);
end
fail_mode = lower(getfielddef(p.damage, 'fail_mode', 'stretch'));
switch lower(p.damage.model)
    case 'bilinear'
        sc_stretch = Q_target ./ s0_b;
        switch fail_mode
            case 'stretch'
                sc_b = sc_stretch;
            case 'opening'
                w_c  = G0_b * area ./ (s0_b * Sce2);
                sc_b = w_c ./ L0;
            case 'energy'
                sqrt_wstar = G0_b * area ./ (s0_b * Sce3);
                sc_b = sqrt_wstar ./ sqrt(max(ce, realmin));
            otherwise
                error('pd1d:failmode', 'Unknown fail_mode "%s".', fail_mode);
        end
    case {'brittle', 'none'}  % PMB
        sc_b = sqrt(Q_target);
    otherwise
        error('pd1d:damage', 'Unknown damage model "%s".', p.damage.model);
end

% make sure sc > s0
n_bad = 0;
if strcmpi(p.damage.model, 'bilinear')
    bad = sc_b <= s0_b;
    n_bad = nnz(bad);
    if n_bad > 0
        sc_b(bad) = s0_b(bad) * (1 + 1e-6);
    end
end

% breakable bonds (never those touching a ghost)
x_lo = p.damage.nofail_layers * dx;
x_hi = L - p.damage.nofail_layers * dx;
breakable = ~isGhost(bi) & ~isGhost(bj) & (X(bi) >= x_lo) & (X(bj) <= x_hi);
if strcmpi(p.damage.model, 'none')
    breakable(:) = false;
end

% single crack: only bonds crossing these planes can break
if isfield(p.damage, 'break_planes') && ~isempty(p.damage.break_planes)
    cross = false(Nb, 1);
    for xc = p.damage.break_planes(:)'
        cross = cross | (X(bi) < xc & X(bj) > xc);
    end
    breakable = breakable & cross;
end

intBond = ~isGhost(bi) & ~isGhost(bj);

% optional pre-cracks
beta0 = ones(Nb, 1);
if isfield(p.damage, 'precrack') && ~isempty(p.damage.precrack)
    for xc = p.damage.precrack(:)'
        beta0(X(bi) < xc & X(bj) > xc) = 0;
    end
end

% short-range contact springs
if isfield(p, 'contact') && p.contact.on
    ds  = min(p.contact.ds_frac * L0, 1.35 * dx);
    csr = p.contact.factor * cb * vol * fac;
else
    ds  = [];
    csr = [];
end

% stable time step
if ~isempty(csr)
    kap = kap + csr ./ ds;
end
ksum = accumarray(bi, kap, [Ntot 1]) + accumarray(bj, kap, [Ntot 1]);
dt_crit = sqrt(2 * p.material.rho / max(ksum(idx.int)));
dt      = p.time.safety * dt_crit;

c0 = sqrt(E / p.material.rho);

% run length
t_ref = NaN;
switch lower(p.time.mode)
    case 'tfail'
        edot = max(abs(p.load.edot), eps);
        if strcmpi(p.damage.model, 'none')
            s_ref = p.material.sigma_u / E;
        elseif exist('sc_stretch', 'var')
            s_ref = mean(sc_stretch);
        else
            s_ref = mean(sc_b);
        end
        t_ref   = s_ref / edot;
        t_total = p.time.t_mult * t_ref;
    case 'transits'
        t_total = p.time.n_transits * L / c0;
    case 'absolute'
        t_total = p.time.t_total;
    otherwise
        error('pd1d:time', 'Unknown time mode "%s".', p.time.mode);
end
nt = max(1, ceil(t_total / dt));

% pack the model
m.p     = p;
m.L     = L;  m.dx = dx;  m.delta = delta;  m.radij = radij;  m.m_eff = m_eff;
m.Nint  = Nint;  m.Ntot = Ntot;  m.nbnd = nbnd;  m.kmax = kmax;
m.X     = X;  m.idx = idx;  m.isGhost = isGhost;
m.area  = area;  m.vol = vol;
m.c0    = c0;  m.cb = cb;  m.E_eff = E_eff;  m.E_ratio = E_ratio;
m.self_force = self_force;  m.Kgeo = Kgeo;  m.volcorr = vcmode;

m.bond.bi = bi;  m.bond.bj = bj;  m.bond.L0 = L0;
m.bond.fac = fac;  m.bond.w = w;  m.bond.cf = cf;  m.bond.ce = ce;
m.bond.s0 = s0_b;  m.bond.sc = sc_b;
m.bond.sigma_u = sig_u_b;  m.bond.G0 = G0_b;
m.bond.breakable = breakable;  m.bond.intBond = intBond;
m.bond.ds = ds;  m.bond.csr = csr;  m.bond.beta0 = beta0;
m.bond.N = Nb;

m.node.sigma_u = sig_u_nd;  m.node.G0 = G0_nd;

m.dt = dt;  m.dt_crit = dt_crit;  m.nt = nt;  m.t_total = nt * dt;  m.t_ref = t_ref;

% summary printout
if p.out.verbose
    fprintf('\n===== pd1d_build =====================================\n');
    fprintf('  L = %.4g m, ndivx = %d, dx = %.4g m\n', L, Nint, dx);
    fprintf('  delta = %.4g m (m = %.3f), ghost layers = %d, bond reach = %d dx\n', ...
            delta, m_eff, nbnd, kmax);
    fprintf('  nodes = %d (%d interior), bonds = %d (%d breakable)\n', ...
            Ntot, Nint, Nb, nnz(breakable));
    if nnz(beta0 == 0) > 0
        fprintf('  pre-cracks: %d at x = %s mm (%d bonds pre-broken)\n', ...
                numel(p.damage.precrack), mat2str(p.damage.precrack(:)'*1e3, 4), nnz(beta0 == 0));
    end
    fprintf('  kernel: %s, n = %d, c = %.6e\n', p.kernel.profile, n, cb);
    fprintf('  discrete stiffness E_eff/E = %.6f%s\n', E_ratio, ...
            tern(p.kernel.renormalize, '  -> renormalised to 1.000000', ''));
    fprintf('  c0 = %.1f m/s\n', c0);
    if ~strcmpi(p.damage.model, 'none')
        fprintf('  damage: %s (%s calibration)\n', p.damage.model, p.damage.gc_relation);
        fprintf('    s0  = %.6e  (mean)\n', mean(s0_b));
        fprintf('    sc  = %.6e  (mean),  sc/s0 = %.2f\n', mean(sc_b), mean(sc_b)/mean(s0_b));
        if strcmpi(p.damage.model, 'bilinear')
            coh = pd1d_cohesive(p, delta, mean(s0_b), mean(sc_b), cb, area, Kgeo);
            fprintf('    law = %s\n', getfielddef(p.damage, 'law', 'triangular'));
            fprintf('    peak stress = %.1f MPa  (sigma_u = %.1f MPa, ratio %.2f)\n', ...
                    coh.sigma_peak/1e6, p.material.sigma_u/1e6, ...
                    coh.sigma_peak/p.material.sigma_u);
            fprintf('    G_eff       = %.4g J/m^2 (input G0 = %.4g, ratio %.2f)\n', ...
                    coh.G_eff, p.material.G0, coh.G_eff/p.material.G0);
            if abs(coh.sigma_peak/p.material.sigma_u - 1) > 0.05 || ...
               abs(coh.G_eff/p.material.G0 - 1) > 0.05
                warning('pd1d:cohesive', ...
                    ['The configured bond law delivers %.2fx sigma_u and %.2fx G0. ' ...
                     'Set p.damage.law = ''triangular'' and p.damage.s0_rule = ' ...
                     '''sigma_u'' for a law that matches its inputs.'], ...
                    coh.sigma_peak/p.material.sigma_u, coh.G_eff/p.material.G0);
            end
        else
            G0_implied = 0.5 * cb * area * mean(sc_b)^2 * Kgeo;
            fprintf('    implied G0 = %.4g J/m^2   (input %.4g)\n', G0_implied, p.material.G0);
            fprintf('    peak stress = %.1f MPa  (brittle: set by G0 and delta,\n', ...
                    E*mean(sc_b)/1e6);
            fprintf('        not independently by sigma_u)\n');
        end
        if n_bad > 0
            warning('pd1d:scLEs0', '%d bonds had sc <= s0 and were clamped.', n_bad);
        end
    else
        fprintf('  damage: OFF (elastic)\n');
    end
    if p.material.het.on
        fprintf('  heterogeneity: %s, seed %d, CV(sigma_u) = %.3f, CV(G0) = %.3f\n', ...
                p.material.het.dist, p.material.het.seed, ...
                std(sig_u_nd)/mean(sig_u_nd), std(G0_nd)/mean(G0_nd));
    else
        fprintf('  heterogeneity: OFF (homogeneous)\n');
    end
    if ~isempty(csr)
        fprintf('  short-range contact: ON (factor %.1f, ds_frac %.2f)\n', ...
                p.contact.factor, p.contact.ds_frac);
    end
    fprintf('  dt_crit = %.4e s, dt = %.4e s (safety %.2f)\n', dt_crit, dt, p.time.safety);
    if isfinite(t_ref)
        fprintf('  t_ref (to reach failure stretch) = %.4e s\n', t_ref);
    end
    fprintf('  t_total = %.4e s, steps = %d\n', m.t_total, nt);
    fprintf('======================================================\n');
end

end

% helpers
function s = tern(c, a, b)
if c, s = a; else, s = b; end
end

function v = getfielddef(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
