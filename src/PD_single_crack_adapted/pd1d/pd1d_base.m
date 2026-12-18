function base = pd1d_base()
% base parameters: ZMR's ceramic, contact on, CV 1 %

base = pd1d_defaults();

% ZMR's ceramic
base.material.rho     = 2750;
base.material.E       = 275e9;
base.material.sigma_u = 300e6;
base.material.G0      = 100;

% kernel n = 1, partial volume, modulus exactly E
base.kernel.n           = 1;
base.kernel.volcorr     = 'ramp';
base.kernel.self_force  = false;
base.kernel.renormalize = true;

% bilinear bond: peak stress sigma_u, energy G0
base.damage.model       = 'bilinear';
base.damage.law         = 'triangular';
base.damage.s0_rule     = 'sigma_u';
base.damage.gc_relation = 'exact1d';
base.damage.fail_mode   = 'stretch';
base.damage.nofail_layers = 0;

% small correlated scatter
base.material.het.on         = true;
base.material.het.dist       = 'normal';
base.material.het.cv_sigma_u = 0.01;
base.material.het.cv_G0      = 0.01;
base.material.het.corr_len   = [];

% loading and run length (fragmentation runs)
base.load.mode   = 'strainrate';
base.time.mode   = 'tfail';
base.time.t_mult = 6;
base.time.safety = 0.5;            % bilinear
base.time.safety_brittle = 0.125;  % PMB, needs a smaller step with contact
base.time.stop_on_saturation = true;
base.time.n_static = 12;
base.time.static_tol = 1e-3;
base.out.n_save  = 120;
base.contact.on  = true;  % contact on

base.frag.min_size = [];  % [] = one horizon
base.out.verbose   = false;
end
