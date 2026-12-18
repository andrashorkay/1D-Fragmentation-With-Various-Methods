function p = pd1d_defaults()
% default parameters, SI units

% geometry
p.geom.L       = 0.050;  % bar length
p.geom.ndivx   = 500;    % number of points
p.geom.m_ratio = 3.015;  % delta = m_ratio*dx
p.geom.delta   = [];     % fixed horizon, overrides m_ratio

% material
p.material.rho     = 2750.0;   % density
p.material.E       = 275.0e9;  % Young's modulus
p.material.sigma_u = 300.0e6;  % strength
p.material.G0      = 100.0;    % fracture energy

% random strength and fracture energy
p.material.het.on         = false;
p.material.het.dist       = 'normal';  % 'normal', 'lognormal' or 'weibull'
p.material.het.cv_sigma_u = 0.10;      % SD/mean
p.material.het.cv_G0      = 0.10;      % SD/mean
p.material.het.sd_sigma_u = [];        % absolute SD, overrides cv
p.material.het.sd_G0      = [];        % absolute SD, overrides cv
p.material.het.weibull_m  = 10;        % Weibull modulus
p.material.het.corr_len   = [];        % [] = E*G0/sigma_u^2
p.material.het.min_frac   = 0.05;      % lower clamp, fraction of the mean
p.material.het.seed       = 1;         % random seed

% kernel
p.kernel.profile     = 'conical';  % 'constant' or 'conical'
p.kernel.n           = 2;          % 1 or 2
p.kernel.volcorr     = 'ramp';     % partial volume: 'ramp' or 'hard'
p.kernel.self_force  = false;      % self-force term
p.kernel.renormalize = true;       % rescale so the bar modulus is exactly E

% bond law
p.damage.model         = 'bilinear';    % 'none', 'brittle' (PMB) or 'bilinear'
p.damage.law           = 'triangular';  % softening shape
p.damage.s0_rule       = 'sigma_u';     % s0 = sigma_u/E
p.damage.fail_mode  = 'stretch';        % fail at a common stretch
p.damage.gc_relation   = 'exact1d';     % Gc calibration
p.damage.precrack      = [];            % x of initial cracks
p.damage.nofail_layers = 0;             % unbreakable layers at each end

% loading
p.load.mode    = 'strainrate';  % 'strainrate', 'endpull', 'pullright' or 'custom'
p.load.edot    = 1.0e4;         % strain rate
p.load.eps0    = 0.0;           % initial uniform strain
p.load.v_end   = 10.0;          % end velocity
p.load.t_ramp  = 1.0e-6;        % ramp time
p.load.u0      = [];            % @(x) initial displacement
p.load.v0      = [];            % @(x) initial velocity
p.load.ghost_u = [];            % @(x,t) ghost displacement

% time
p.time.safety     = 0.5;      % dt = safety*dt_crit
p.time.mode       = 'tfail';  % 'tfail', 'transits' or 'absolute'
p.time.t_mult     = 8.0;      % t_total = t_mult*t_ref
p.time.n_transits = 4;        % t_total = n_transits*L/c
p.time.t_total    = [];       % run length (absolute)

p.time.stop_on_saturation = true;  % stop when dissipation stops growing
p.time.n_static           = 12;    % over this many snapshots
p.time.static_tol         = 1e-6;  % relative change

% short-range contact
p.contact.on      = false;
p.contact.factor  = 5.0;  % contact stiffness / bond stiffness
p.contact.ds_frac = 0.9;  % starts at ds_frac * bond length

% fragments
p.frag.beta_tol   = 0.0;   % bond broken when beta <= beta_tol
p.frag.min_size   = [];    % smallest fragment, [] = delta
p.frag.phi_thresh = 0.90;  % old damage-threshold count

% output
p.out.n_save  = 100;  % number of snapshots
p.out.verbose = true;
p.out.n_print = 20;  % progress lines

end
