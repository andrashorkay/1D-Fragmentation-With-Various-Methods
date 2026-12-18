% Controlled comparison with the C++ fixedleft_free_single_crack.ini
% Run from MATLAB with: run_fixedleft_free_single_crack
here = fileparts(mfilename('fullpath'));
addpath(here);
p = pd1d_base();
p.geom.L = 0.005;
p.geom.ndivx = 800;
p.geom.delta = 5.015e-5;
p.material.rho = 3900;
p.material.E = 370e9;
p.material.sigma_u = 262e6;
p.material.G0 = 50;
p.material.het.on = false;
p.kernel.profile = 'conical';
p.kernel.n = 1;
p.kernel.volcorr = 'ramp';
p.kernel.self_force = false;
p.kernel.renormalize = true;
p.damage.model = 'bilinear';
p.damage.law = 'triangular';
p.damage.s0_rule = 'sigma_u';
p.damage.fail_mode = 'stretch';
p.damage.gc_relation = 'exact1d';
p.damage.break_planes = p.geom.L/2;
p.load.mode = 'fixedleft_free';
p.load.edot = 1e5;
p.time.mode = 'absolute';
p.time.t_total = 0.5e-6;
p.time.safety = 0.25;
p.time.stop_on_saturation = false;
p.contact.on = false;
p.out.n_save = 501;
p.out.verbose = false;
[r, mdl] = pd1d_run(p);
% Energies in J; compare to C++ without an area conversion.
output = [r.t(:), r.KE(:), r.SE(:), r.DISS(:), r.WEXT(:), r.nfrag_raw(:)];
outfile = fullfile(here, 'fixedleft_free_matlab.csv');
fid = fopen(outfile, 'w');
assert(fid ~= -1, 'Cannot open MATLAB results file');
fprintf(fid, 'time,kinetic_energy,elastic_energy,fracture_energy,external_work,raw_num_fragments\n');
fclose(fid);
writematrix(output, outfile, 'WriteMode', 'append');
fprintf('Saved MATLAB: %s\n', outfile);
fprintf('Final raw fragments: %d; fracture energy %.6g J; energy balance rel %.3g\n', ...
    r.nfrag_raw(end), r.DISS(end), r.chk.energy_drift);
