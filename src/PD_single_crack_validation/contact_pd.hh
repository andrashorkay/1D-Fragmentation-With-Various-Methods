#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pdcontact {
struct Config {
    double L=0.050, delta=0.0, m_ratio=3.015, area=0.0;
    int ndivx=500;
    double rho=2750., E=275e9, sigma_u=300e6, G0=100.;
    bool heterogeneity=false;
    std::string distribution="normal";
    double cv_sigma=0.10, cv_G0=0.10, sd_sigma=-1.0, sd_G0=-1.0;
    double weibull_m=10., corr_len=0.0, min_frac=0.05;
    unsigned seed=1;
    std::string kernel="conical", volcorr="ramp";
    int kernel_n=2;
    bool self_force=false, renormalize=true;
    std::string damage="bilinear", law="triangular", s0_rule="sigma_u", fail_mode="stretch", gc_relation="exact1d";
    std::vector<double> break_planes, precracks;
    int nofail_layers=0;
    std::string load="strainrate";
    double edot=1e4, eps0=0, v_end=10.0, t_ramp=1e-6;
    double safety=0.5;
    std::string time_mode="tfail";
    double t_mult=8.0, n_transits=4, t_total=0.0;
    bool stop_on_saturation=true;
    int n_static=12;
    double static_tol=1e-6;
    bool contact=false;
    double contact_factor=5.0, contact_ds_frac=0.9;
    double beta_tol=0, min_size=0.0, phi_thresh=0.90;
    int n_save=100, n_print=20;
    bool verbose=true, save_points=true, save_events=false;
    std::string field_file="", output_dir="results";
};
Config read_config(const std::string& path);

struct Bond {
    int i=0,j=0, shell=0;
    double L0=0, fac=0, weight=0, cf=0, ce=0;
    double sig=0, Gc=0, s0=0, sc=0, sc_stretch=0;
    double ds=0, csr=0, beta=1, smax=0;
    bool breakable=false, interior=false;
};
struct Model {
    Config p;
    int Nint=0, Ntot=0, nbnd=0, kmax=0;
    double dx=0, delta=0, area=0, volume=0, cb=0, E_ratio=0;
    double Sce=0, dt=0, dt_crit=0, t_ref=0, final_t=0;
    int64_t nt=0;
    std::vector<double> X, sig_node, gc_node;
    std::vector<Bond> bonds;
};
enum class MaterialMode { MatlabGenerator, SharedField };
Model build_model(const Config&, MaterialMode);
void run(const Model&);
int launch(int argc, char** argv, MaterialMode);
} // namespace pdcontact
