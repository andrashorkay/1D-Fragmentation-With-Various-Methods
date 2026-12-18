function [res, m] = pd1d_run(p, m)
% runs the bar: velocity Verlet with damage, contact and energies

if nargin < 2 || isempty(m)
    m = pd1d_build(p);
end

% unpack the model
X    = m.X;      Ntot = m.Ntot;   Nint = m.Nint;
iint = m.idx.int;
ig   = [m.idx.gl; m.idx.gr];
rho  = p.material.rho;
vol  = m.vol;
dt   = m.dt;     nt = m.nt;

bi = m.bond.bi;  bj = m.bond.bj;  L0 = m.bond.L0;
cf = m.bond.cf;  ce = m.bond.ce;  Nb = m.bond.N;
bij = [bi; bj];

% damage and contact data
model    = lower(p.damage.model);
doDamage = ~strcmpi(model, 'none');
doContact = isfield(p, 'contact') && p.contact.on;
ds_c  = m.bond.ds;
csr_c = m.bond.csr;
bidx     = find(m.bond.breakable);
sc_b     = m.bond.sc(bidx);
s0_b     = m.bond.s0(bidx);
ce_b     = ce(bidx);

% initial state
u    = zeros(Ntot, 1);
v    = zeros(Ntot, 1);
beta = m.bond.beta0;
smax = zeros(numel(bidx), 1);
beta_b = beta(bidx);

switch lower(p.load.mode)
    case 'strainrate'
        v(:) = p.load.edot * (X - m.L / 2);  % uniform strain-rate field
        if isfield(p.load, 'eps0') && ~isempty(p.load.eps0) && p.load.eps0 ~= 0
            u(:) = p.load.eps0 * (X - m.L / 2);
        end
    case 'fixedleft_free'
        % Only an INITIAL velocity field; no subsequent boundary work.
        % This releases the right end whilst clamping left ghost particles.
        v(iint) = p.load.edot * X(iint);
    case {'endpull', 'pullright'}  % start at rest
    case 'custom'
        if ~isempty(p.load.u0), u(:) = p.load.u0(X); end
        if ~isempty(p.load.v0), v(:) = p.load.v0(X); end
    otherwise
        error('pd1d:load', 'Unknown load mode "%s".', p.load.mode);
end
[u, v] = pd_bc(u, v, 0.0, p, m, ig);

% snapshot steps
save_steps = unique([0, round(linspace(0, nt, max(2, p.out.n_save))), nt]);
ns = numel(save_steps);

res.t     = zeros(1, ns);
res.U     = zeros(Nint, ns);
res.V     = zeros(Nint, ns);
res.PHI   = zeros(Nint, ns);
res.nfrag = zeros(1, ns);
res.nfrag_phi = zeros(1, ns);
res.nfrag_raw = zeros(1, ns);
res.ncontact  = zeros(1, ns);
res.debris    = zeros(1, ns);
res.KE    = zeros(1, ns);
res.SE    = zeros(1, ns);
res.DISS  = zeros(1, ns);
res.WEXT  = zeros(1, ns);
res.mom   = zeros(1, ns);
res.maxs  = zeros(1, ns);
res.frag_sizes = cell(1, ns);
res.frag_x     = cell(1, ns);

% initial forces
[s, sg] = pd_stretch(u, X, bi, bj, L0);
fb = pd_bondforce(beta, cf, s, sg, L0, doContact, ds_c, csr_c);
f  = accumarray(bij, [fb; -fb], [Ntot 1]);
a  = f(iint) / rho;

% dissipated energy and external work
Dtot   = 0.0;
Wext   = 0.0;
Pprev  = -sum(f(ig) .* v(ig)) * vol;
asym   = 0.0;

ksave = 1;
saturated = false;
[res, ksave] = store(res, ksave, 0.0, u, v, beta, s, Dtot, Wext, p, m, iint);

if p.out.verbose
    fprintf('\n--- pd1d_run: %d steps, dt = %.3e s ---\n', nt, dt);
end
nprint = max(1, floor(nt / max(1, p.out.n_print)));
tic;

% time loop
for tt = 1:nt
    t = tt * dt;

    % half-step velocity, new positions
    vh      = v(iint) + 0.5 * dt * a;
    u(iint) = u(iint) + dt * vh;

    % ghosts follow the loading
    [u, v] = pd_bc(u, v, t, p, m, ig);

    [s, sg] = pd_stretch(u, X, bi, bj, L0);

    % damage from the max stretch so far
    if doDamage
        sb   = s(bidx);
        smax = max(smax, sb);
        switch model
            case 'brittle'
                bnew = beta_b;
                bnew(smax > sc_b) = 0.0;  % PMB: broken for good
            case 'bilinear'
                bnew = pd1d_beta(p, smax, s0_b, sc_b);
                bnew = min(beta_b, bnew);  % no healing
        end
        % energy released this step
        Dtot   = Dtot + sum(ce_b .* (beta_b - bnew) .* sb.^2);
        beta_b = bnew;
        beta(bidx) = beta_b;
    end

    % new forces, second half of the velocity step
    fb = pd_bondforce(beta, cf, s, sg, L0, doContact, ds_c, csr_c);
    f  = accumarray(bij, [fb; -fb], [Ntot 1]);
    a  = f(iint) / rho;
    v(iint) = vh + 0.5 * dt * a;

    % work done by the ghosts (trapezoidal rule)
    Pnow  = -sum(f(ig) .* v(ig)) * vol;
    Wext  = Wext + 0.5 * dt * (Pprev + Pnow);
    Pprev = Pnow;

    % force antisymmetry check
    fmax = max(abs(f));
    if fmax > 0
        asym = max(asym, abs(sum(f)) / fmax);
    end

    % snapshot; stop once dissipation has stalled
    if ksave <= ns && tt == save_steps(ksave)
        [res, ksave] = store(res, ksave, t, u, v, beta, s, Dtot, Wext, p, m, iint);

        if p.time.stop_on_saturation && Dtot > 0
            kprev = (ksave - 1) - p.time.n_static;
            if kprev >= 1 && res.DISS(kprev) > 0 && ...
               (Dtot - res.DISS(kprev)) <= p.time.static_tol * Dtot
                saturated = true;
                break
            end
        end
    end

    if p.out.verbose && (mod(tt, nprint) == 0 || tt == nt)
        fprintf('  step %6d/%d  t = %8.3f us  max|u| = %9.3e m  max s = %9.3e  Nfrag = %d\n', ...
                tt, nt, t * 1e6, max(abs(u(iint))), max([s(beta > 0); -inf]), ...
                pd1d_fragments(m, beta > p.frag.beta_tol));
    end
end

wall = toc;

% trim unused snapshots
nk = ksave - 1;
for fn = {'t','nfrag','nfrag_phi','nfrag_raw','ncontact','debris','KE','SE','DISS','WEXT','mom','maxs'}
    res.(fn{1}) = res.(fn{1})(1:nk);
end
for fn = {'U','V','PHI'}
    res.(fn{1}) = res.(fn{1})(:, 1:nk);
end
res.frag_sizes = res.frag_sizes(1:nk);
res.frag_x     = res.frag_x(1:nk);
res.saturated  = saturated;
res.steps_run  = tt;

res.beta   = beta;
res.smax_b = smax;
res.bidx   = bidx;
res.x      = X(iint);
res.dt     = dt;
res.nt     = nt;
res.wall   = wall;

% energy balance check
res.chk.force_asym = asym;
E0 = res.KE(1) + res.SE(1) + res.DISS(1);
res.chk.energy_res = (res.KE + res.SE + res.DISS) - E0 - res.WEXT;
Escale = max(max(abs(res.KE + res.SE + res.DISS)), eps);
res.chk.energy_drift = max(abs(res.chk.energy_res)) / Escale;

if p.out.verbose
    fprintf('--- done in %.2f s ---\n', wall);
    fprintf('  force antisymmetry  : %.3e  (machine zero expected)\n', asym);
    fprintf('  energy balance drift: %.3e  (relative)\n', res.chk.energy_drift);
    fprintf('  final fragments     : %d\n', res.nfrag(end));
    if saturated
        fprintf('  stopped early at step %d/%d (fragmentation saturated)\n', tt, nt);
    end
end

end

function fb = pd_bondforce(beta, cf, s, sg, L0, doContact, ds, csr)
% bond force, plus contact repulsion when points get too close
fb = beta .* cf .* s .* sg;
if doContact
    pen = L0 .* (1 + s) - ds;
    hit = pen < 0;
    if any(hit)
        fb(hit) = fb(hit) + csr(hit) .* pen(hit) ./ ds(hit) .* sg(hit);
    end
end
end

function [s, sg] = pd_stretch(u, X, bi, bj, L0)
% bond stretch and direction
y  = X + u;
dy = y(bj) - y(bi);
s  = (abs(dy) - L0) ./ L0;
sg = sign(dy);
end

function [u, v] = pd_bc(u, v, t, p, m, ig)
% ghost displacement and velocity
Xg = m.X(ig);
switch lower(p.load.mode)
    case 'fixedleft_free'
        u(ig) = 0;
        v(ig) = 0;
    case 'strainrate'
        e0 = 0;
        if isfield(p.load, 'eps0') && ~isempty(p.load.eps0), e0 = p.load.eps0; end
        vg    = p.load.edot * (Xg - m.L / 2);
        u(ig) = (e0 + p.load.edot * t) * (Xg - m.L / 2);
        v(ig) = vg;

    case 'endpull'  % both ends pulled
        sgn   = sign(Xg - m.L / 2);
        [r, R] = pd1d_ramp(t, p.load.t_ramp);
        u(ig) = sgn * p.load.v_end * R;
        v(ig) = sgn * p.load.v_end * r;

    case 'pullright'  % left fixed, right pulled
        right = double(Xg > m.L / 2);
        [r, R] = pd1d_ramp(t, p.load.t_ramp);
        u(ig) = right * p.load.v_end * R;
        v(ig) = right * p.load.v_end * r;

    case 'custom'
        if isempty(p.load.ghost_u)
            u(ig) = 0.0;
        else
            u(ig) = p.load.ghost_u(Xg, t);
        end
        v(ig) = 0.0;
end
end

function [res, k] = store(res, k, t, u, v, beta, s, Dtot, Wext, p, m, iint)
% save fields, fragments and energies at snapshot k
vol = m.vol;
rho = p.material.rho;

res.t(k)   = t;
res.U(:,k) = u(iint);
res.V(:,k) = v(iint);

% damage: lost fraction of bond volume at each node
wgt = vol * m.bond.fac;
num = accumarray([m.bond.bi; m.bond.bj], [beta .* wgt; beta .* wgt], [m.Ntot 1]);
den = accumarray([m.bond.bi; m.bond.bj], [wgt; wgt],                 [m.Ntot 1]);
phi = 1 - num ./ max(den, eps);
res.PHI(:,k) = phi(iint);

% fragments
act = beta > p.frag.beta_tol;
[nf, xcut, sizes, st] = pd1d_fragments(m, act);
res.nfrag(k)      = nf;
res.frag_x{k}     = xcut;
res.frag_sizes{k} = sizes;
res.nfrag_raw(k)  = st.nraw;
res.debris(k)     = st.debris_frac;

ph = res.PHI(:,k);
res.nfrag_phi(k) = 1 + nnz(ph(2:end) >= p.frag.phi_thresh & ph(1:end-1) < p.frag.phi_thresh);

% energies (strain energy includes contact springs)
res.KE(k)   = 0.5 * rho * vol * sum(v(iint).^2);
res.SE(k)   = sum(m.bond.ce .* beta .* s.^2);
if ~isempty(m.bond.ds)
    pen = m.bond.L0 .* (1 + s) - m.bond.ds;
    hit = pen < 0;
    res.SE(k)     = res.SE(k) + sum(0.5 * m.bond.csr(hit) .* pen(hit).^2 ./ m.bond.ds(hit)) * vol;
    res.ncontact(k) = nnz(hit);
else
    res.ncontact(k) = 0;
end
res.DISS(k) = Dtot;
res.WEXT(k) = Wext;
res.mom(k)  = rho * vol * sum(v);
live = beta > 0;
res.maxs(k) = max([s(live); -inf]);

k = k + 1;
end
