#include "contact_pd.hh"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace pdcontact {
namespace {
std::string trim(const std::string& s) {
    auto a = s.find_first_not_of(" \r\n\t");
    if(a==std::string::npos) return "";
    auto b = s.find_last_not_of(" \r\n\t");
    return s.substr(a,b-a+1);
}
bool as_bool(const std::string& v) {
    if(v=="1"||v=="true"||v=="on"||v=="yes")return true;
    if(v=="0"||v=="false"||v=="off"||v=="no")return false;
    throw std::runtime_error("Invalid boolean: "+v);
}
std::vector<double> as_vec(std::string s) {
    for(char& c:s)if(c==','||c==';'||c=='['||c==']')c=' ';
    std::stringstream ss(s); double x; std::vector<double> v;
    while(ss>>x)v.push_back(x);
    return v;
}
}
Config read_config(const std::string& path) {
    std::ifstream f(path);
    if(!f)throw std::runtime_error("Cannot open config: "+path);
    Config p; std::string line; int line_no=0;
    while(std::getline(f,line)) {
        ++line_no;
        const auto hash=line.find('#');
        if(hash!=std::string::npos)line.resize(hash);
        line=trim(line);
        if(line.empty())continue;
        const auto eq=line.find('=');
        if(eq==std::string::npos)throw std::runtime_error("Expected key = value at line "+std::to_string(line_no));
        const auto k=trim(line.substr(0,eq)),v=trim(line.substr(eq+1));
        if(k=="geom.L")p.L=std::stod(v);
        else if(k=="geom.ndivx")p.ndivx=std::stoi(v);
        else if(k=="geom.delta")p.delta=std::stod(v);
        else if(k=="geom.m_ratio")p.m_ratio=std::stod(v);
        else if(k=="geom.area")p.area=std::stod(v);
        else if(k=="material.rho")p.rho=std::stod(v);
        else if(k=="material.E")p.E=std::stod(v);
        else if(k=="material.sigma_u")p.sigma_u=std::stod(v);
        else if(k=="material.G0")p.G0=std::stod(v);
        else if(k=="material.field_file")p.field_file=v;
        else if(k=="material.het.on")p.heterogeneity=as_bool(v);
        else if(k=="material.het.dist")p.distribution=v;
        else if(k=="material.het.cv_sigma_u")p.cv_sigma=std::stod(v);
        else if(k=="material.het.cv_G0")p.cv_G0=std::stod(v);
        else if(k=="material.het.sd_sigma_u")p.sd_sigma=std::stod(v);
        else if(k=="material.het.sd_G0")p.sd_G0=std::stod(v);
        else if(k=="material.het.weibull_m")p.weibull_m=std::stod(v);
        else if(k=="material.het.corr_len")p.corr_len=std::stod(v);
        else if(k=="material.het.min_frac")p.min_frac=std::stod(v);
        else if(k=="material.het.seed")p.seed=static_cast<unsigned>(std::stoul(v));
        else if(k=="kernel.profile")p.kernel=v;
        else if(k=="kernel.n")p.kernel_n=std::stoi(v);
        else if(k=="kernel.volcorr")p.volcorr=v;
        else if(k=="kernel.self_force")p.self_force=as_bool(v);
        else if(k=="kernel.renormalize")p.renormalize=as_bool(v);
        else if(k=="damage.model")p.damage=v;
        else if(k=="damage.law")p.law=v;
        else if(k=="damage.s0_rule")p.s0_rule=v;
        else if(k=="damage.fail_mode")p.fail_mode=v;
        else if(k=="damage.gc_relation")p.gc_relation=v;
        else if(k=="damage.break_planes")p.break_planes=as_vec(v);
        else if(k=="damage.precrack")p.precracks=as_vec(v);
        else if(k=="damage.nofail_layers")p.nofail_layers=std::stoi(v);
        else if(k=="load.mode")p.load=v;
        else if(k=="load.edot")p.edot=std::stod(v);
        else if(k=="load.eps0")p.eps0=std::stod(v);
        else if(k=="load.v_end")p.v_end=std::stod(v);
        else if(k=="load.t_ramp")p.t_ramp=std::stod(v);
        else if(k=="time.safety")p.safety=std::stod(v);
        else if(k=="time.mode")p.time_mode=v;
        else if(k=="time.t_mult")p.t_mult=std::stod(v);
        else if(k=="time.n_transits")p.n_transits=std::stoi(v);
        else if(k=="time.t_total")p.t_total=std::stod(v);
        else if(k=="time.stop_on_saturation")p.stop_on_saturation=as_bool(v);
        else if(k=="time.n_static")p.n_static=std::stoi(v);
        else if(k=="time.static_tol")p.static_tol=std::stod(v);
        else if(k=="contact.on")p.contact=as_bool(v);
        else if(k=="contact.factor")p.contact_factor=std::stod(v);
        else if(k=="contact.ds_frac")p.contact_ds_frac=std::stod(v);
        else if(k=="frag.beta_tol")p.beta_tol=std::stod(v);
        else if(k=="frag.min_size")p.min_size=std::stod(v);
        else if(k=="frag.phi_thresh")p.phi_thresh=std::stod(v);
        else if(k=="out.n_save")p.n_save=std::stoi(v);
        else if(k=="out.n_print")p.n_print=std::stoi(v);
        else if(k=="out.verbose")p.verbose=as_bool(v);
        else if(k=="out.save_points")p.save_points=as_bool(v);
        else if(k=="out.save_events")p.save_events=as_bool(v);
        else if(k=="out.dir")p.output_dir=v;
        else throw std::runtime_error("Unknown config key '"+k+"' at line "+std::to_string(line_no));
    }
    if(p.L<=0||p.ndivx<3||p.E<=0||p.rho<=0||p.G0<=0||p.sigma_u<=0||p.safety<=0||p.n_save<2)
        throw std::runtime_error("Nonphysical geometry/material/time parameter");
    if(p.kernel_n!=1 && p.kernel_n!=2)throw std::runtime_error("kernel.n must be 1 or 2");
    return p;
}
} // namespace pdcontact
