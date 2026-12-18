% single crack: bar fixed on the left, pulled on the right, can break only at its centre
clear;
here = fileparts(mfilename('fullpath'));
addpath(here);

% pull speed [m/s], run length [s], snapshots, grid
V_END = 1.0;
T_END = 60e-6;
NSAVE = 3000;
DELTA = 15.045e-6;    M = 5.015;    NDIV = 1668;

% PMB and bilinear
laws = {'brittle', 'PMB'; 'bilinear', 'bilinear'};
sc   = struct([]);
for j = 1:size(laws, 1)
    p = pd1d_base();
    p.material.het.on      = false;  % no disorder
    p.kernel.profile       = 'constant';
    p.damage.model         = laws{j, 1};
    p.geom.delta           = DELTA;
    p.geom.ndivx           = NDIV;
    p.geom.L               = NDIV * DELTA / M;
    p.damage.break_planes  = p.geom.L / 2;  % only bonds across the centre can break
    p.load.mode            = 'pullright';   % left fixed, right pulled
    p.load.v_end           = V_END;
    p.load.t_ramp          = p.geom.L / sqrt(p.material.E / p.material.rho);  % ramp over one wave transit
    p.time.mode            = 'absolute';
    p.time.t_total         = T_END;
    p.time.stop_on_saturation = false;
    p.out.n_save           = NSAVE;
    p.out.verbose          = false;
    if strcmp(laws{j, 1}, 'brittle'), p.time.safety = p.time.safety_brittle; end  % smaller step for PMB

    tic;  [r, mdl] = pd1d_run(p);  wall = toc;

    % energies per unit area [J/m^2] and centre-gap opening
    A  = mdl.dx^2;
    nc = mdl.Nint / 2;  % last point left of the centre
    e.law     = laws{j, 2};
    e.t       = r.t(:)';
    e.U       = r.SE(:)' / A;
    e.K       = r.KE(:)' / A;
    e.D       = r.DISS(:)' / A;
    e.W       = r.WEXT(:)' / A;
    e.opening = r.U(nc + 1, :) - r.U(nc, :);
    e.n_breakable = nnz(mdl.bond.breakable);
    e.L = mdl.L;  e.dx = mdl.dx;  e.delta = mdl.delta;  e.dt = mdl.dt;  e.safety = p.time.safety;
    e.v_end = V_END;  e.Gc = p.material.G0;  e.wall = wall;
    % energy balance, time of first damage
    e.balance = max(abs(e.U + e.K + e.D - e.W)) / max(e.W(end), eps);
    k1 = find(e.D > 0, 1);
    if isempty(k1), e.t_first = NaN; else, e.t_first = e.t(k1); end
    if isempty(sc), sc = e; else, sc(end + 1) = e; end  %#ok<SAGROW>

    fprintf(['%-8s: %d breakable bonds; dt %.3g s (safety %.3g); %.0f s wall\n' ...
             '          first damage at %.3g s; peak U %.4g Gc; D end %.4g Gc; K end %.4g Gc; ' ...
             'W end %.4g Gc; balance %.1e; centre gap opened %.3g um\n'], ...
            e.law, e.n_breakable, e.dt, e.safety, wall, e.t_first, max(e.U) / e.Gc, ...
            e.D(end) / e.Gc, e.K(end) / e.Gc, e.W(end) / e.Gc, e.balance, e.opening(end) * 1e6);
end
save(fullfile(here, 'single_crack_results.mat'), 'sc');
