#include "contact_pd.hh"
#include "material_field.hh"  // the EXISTING src/common/MaterialField implementation
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#include <map>

namespace pdcontact {
namespace {
double clamp(double x,double a,double b){return std::max(a,std::min(b,x));}
std::vector<double> correlated_normals(const Config& p,const std::vector<double>& X,
                                       double dx,double delta,std::mt19937& gen){
    std::normal_distribution<double> norm(0.0,1.0);
    const double Lc = p.corr_len>0 ? p.corr_len : p.E*p.G0/(p.sigma_u*p.sigma_u);
    std::vector<double> z(X.size(),0.0);
    if(Lc<=0||Lc<dx) {for(auto& v:z)v=norm(gen);return z;}
    const double dref=Lc/8.0, pad=std::max(8.0*Lc,4.0*delta);
    const std::size_t M=static_cast<std::size_t>(std::floor((p.L+2*pad)/dref + 1e-10))+1;
    if(M>50000000)throw std::runtime_error("MATLAB reference random grid is too large");
    std::vector<double> zr(M), smoothed(M,0.0);
    for(auto& v:zr)v=norm(gen);
    const double ns=Lc/dref;
    const int h=static_cast<int>(std::ceil(3*ns));
    std::vector<double> kernel(2*h+1);
    double total=0, total_sq=0;
    for(int q=-h;q<=h;++q) {kernel[q+h]=std::exp(-0.5*std::pow(q/ns,2));total+=kernel[q+h];}
    for(auto& k:kernel){k/=total;total_sq+=k*k;}
    for(std::size_t i=0;i<M;++i) {
        double v=0;
        for(int q=-h;q<=h;++q) {
            auto j=static_cast<long long>(i)+q;
            j=std::max(0LL,std::min(static_cast<long long>(M-1),j));
            v+=kernel[q+h]*zr[static_cast<std::size_t>(j)];
        }
        smoothed[i]=v/std::sqrt(total_sq);
    }
    for(std::size_t i=0;i<X.size();++i) {
        const double index=(X[i]+pad)/dref;
        const long long a=static_cast<long long>(std::floor(index));
        const double alpha=index-a;
        if(a<0)z[i]=smoothed.front()+(index)*(smoothed[1]-smoothed[0]);
        else if(static_cast<std::size_t>(a+1)>=M)z[i]=smoothed.back()+(index-(M-1))*(smoothed.back()-smoothed[M-2]);
        else z[i]=(1-alpha)*smoothed[static_cast<std::size_t>(a)]+alpha*smoothed[static_cast<std::size_t>(a+1)];
    }
    return z;
}
double marginal(const Config& p,double mean,double sd,double z) {
    if(p.distribution=="normal")return mean+sd*z;
    if(p.distribution=="lognormal") {
        double sig=std::sqrt(std::log(1+std::pow(sd/mean,2)));
        double lam=std::log(mean)-0.5*sig*sig;
        return std::exp(lam+sig*z);
    }
    if(p.distribution=="weibull") {
        double lam=mean/std::tgamma(1+1/p.weibull_m);
        double uu=clamp(0.5*std::erfc(-z/std::sqrt(2.0)),std::numeric_limits<double>::min(),1-std::numeric_limits<double>::epsilon());
        return lam*std::pow(-std::log(uu),1/p.weibull_m);
    }
    throw std::runtime_error("Unsupported heterogeneity distribution: "+p.distribution);
}
}
Model build_model(const Config& p,MaterialMode mode){
    Model m; m.p=p;
    m.Nint=p.ndivx; m.dx=p.L/p.ndivx;
    m.delta=p.delta>0?p.delta:p.m_ratio*m.dx;
    m.kmax=static_cast<int>(std::floor((m.delta+0.5*m.dx)/m.dx+1e-12));
    m.nbnd=m.kmax; m.Ntot=m.Nint+2*m.nbnd;
    m.area=p.area>0?p.area:m.dx*m.dx;
    m.volume=m.area*m.dx;
    if(m.kmax<1)throw std::runtime_error("Horizon too small for any bonds");
    m.X.resize(m.Ntot);
    for(int i=0;i<m.Ntot;++i)m.X[i]=(i-m.nbnd+0.5)*m.dx;
    auto ghost=[&](int i){return i<m.nbnd||i>=m.nbnd+m.Nint;};
    // MATLAB generator: nodal fields and bond endpoint averaging.
    // Shared-field version: exact existing MaterialField interpolation and midpoint evaluation.
    MaterialField field;
    if(mode==MaterialMode::SharedField) {
        if(p.field_file.empty())throw std::runtime_error("Set material.field_file in shared-field config");
        field=MaterialField::load(p.field_file);
    }
    m.sig_node.assign(m.Ntot,p.sigma_u);
    m.gc_node.assign(m.Ntot,p.G0);
    if(mode==MaterialMode::SharedField){
        for(int i=0;i<m.Ntot;++i){
            double xc=m.X[i]-p.L/2;
            m.sig_node[i]=field.GetSigmac(xc);
            m.gc_node[i]=field.GetGc(xc);
        }
    } else if(p.heterogeneity) {
        std::mt19937 gen(p.seed);
        const auto z1=correlated_normals(p,m.X,m.dx,m.delta,gen);
        const auto z2=correlated_normals(p,m.X,m.dx,m.delta,gen);
        const double sds=p.sd_sigma>=0?p.sd_sigma:p.cv_sigma*p.sigma_u;
        const double sdg=p.sd_G0>=0?p.sd_G0:p.cv_G0*p.G0;
        for(int i=0;i<m.Ntot;++i) {
            m.sig_node[i]=std::max(marginal(p,p.sigma_u,sds,z1[i]),p.min_frac*p.sigma_u);
            m.gc_node[i]=std::max(marginal(p,p.G0,sdg,z2[i]),p.min_frac*p.G0);
        }
    }
    const double kc=p.E/(m.area*std::pow(m.delta,3-p.kernel_n));
    m.cb=(p.kernel=="conical"?(4-p.kernel_n)*(3-p.kernel_n): (3-p.kernel_n))*kc;
    if(p.kernel!="conical"&&p.kernel!="constant")throw std::runtime_error("Unsupported kernel profile");
    m.bonds.reserve(static_cast<std::size_t>(m.Ntot)*m.kmax);
    for(int k=1;k<=m.kmax;++k){
        const double len=k*m.dx;
        double fac=0;
        if(p.volcorr=="ramp")fac=clamp((m.delta+0.5*m.dx-len)/m.dx,0.,1.);
        else if(p.volcorr=="hard")fac=len<=m.delta*(1+1e-12)?1:0;
        else throw std::runtime_error("Unsupported partial-volume correction");
        double weight=(p.kernel=="conical")?std::max(0.0,1.0-len/m.delta):1.0;
        if(p.kernel=="conical"&&len>=m.delta*(1-1e-12))weight=0;
        if(fac<=0||weight<=0)continue;
        for(int i=0;i<m.Ntot-k;++i){
            // A traction-free right boundary has NO ghost bonds on that side.
            // Keep the MATLAB ghost convention at the fixed left boundary.
            if(p.load=="fixedleft_free" && i+k>=m.nbnd+m.Nint)continue;
            Bond b; b.i=i;b.j=i+k;b.shell=k;b.L0=len;b.fac=fac;b.weight=weight;
            b.cf=m.cb*weight*std::pow(len,1-p.kernel_n)*m.volume*fac;
            if(p.self_force && k==1) b.cf+=0.5*m.cb*std::pow(m.dx,1-p.kernel_n)*m.volume;
            b.interior=!ghost(i)&&!ghost(i+k);
            b.breakable=b.interior && m.X[i]>=p.nofail_layers*m.dx &&
                        m.X[i+k]<=p.L-p.nofail_layers*m.dx && p.damage!="none";
            if(!p.break_planes.empty()){
                bool crosses=false;
                for(double x:p.break_planes) crosses|=m.X[i]<x&&m.X[i+k]>x;
                b.breakable&=crosses;
            }
            for(double x:p.precracks)if(m.X[i]<x&&m.X[i+k]>x)b.beta=0.0;
            if(mode==MaterialMode::SharedField){
                double xc=0.5*(m.X[i]+m.X[i+k])-p.L/2;
                b.sig=field.GetSigmac(xc);b.Gc=field.GetGc(xc);
            }else{
                b.sig=0.5*(m.sig_node[i]+m.sig_node[i+k]);
                b.Gc=0.5*(m.gc_node[i]+m.gc_node[i+k]);
            }
            m.bonds.push_back(b);
        }
    }
    const int mid=m.nbnd+static_cast<int>(std::lround(m.Nint/2.0))-1;
    double Eeff=0;
    for(const auto& b:m.bonds)if(b.i==mid||b.j==mid)Eeff+=b.cf*b.L0;
    Eeff*=0.5;
    if(Eeff<=0)throw std::runtime_error("Nonpositive calibrated modulus");
    m.E_ratio=Eeff/p.E;
    if(p.renormalize){double factor=p.E/Eeff;for(auto& b:m.bonds)b.cf*=factor;m.cb*=factor;}
    std::map<int,double> ce_shell;
    for(auto& b:m.bonds){
        b.ce=0.5*b.cf*b.L0*m.volume;
        ce_shell.emplace(b.shell,b.ce);
    }
    double Sce=0,Sce2=0,Sce3=0;
    for(const auto& kv:ce_shell){
        int k=kv.first;double ce=kv.second,L0=k*m.dx;
        Sce+=k*ce;Sce2+=k*ce/L0;Sce3+=k*std::sqrt(std::max(0.,ce));
    }
    m.Sce=Sce;
    if(Sce<=0||Sce2<=0||Sce3<=0)throw std::runtime_error("Nonpositive geometric fracture normalisation");
    double sum_scstretch=0;std::size_t ns=0;
    std::vector<double> ksum(m.Ntot,0);
    for(auto& b:m.bonds){
        const double Q=p.gc_relation=="exact1d"?b.Gc*m.area/Sce:
             p.gc_relation=="legacy56"?(5.0/6.0)*b.Gc/(p.E*m.delta):
             throw std::runtime_error("Unsupported Gc calibration");
        b.s0=b.sig/p.E*(p.s0_rule=="half_sigma_u"?0.5:1.0);
        if(p.s0_rule!="sigma_u"&&p.s0_rule!="half_sigma_u")throw std::runtime_error("Unsupported elastic-limit rule");
        b.sc_stretch=(p.damage=="bilinear")?Q/b.s0:std::sqrt(Q);
        if(p.damage=="bilinear"){
            if(p.fail_mode=="stretch")b.sc=b.sc_stretch;
            else if(p.fail_mode=="opening")b.sc=(b.Gc*m.area/(b.s0*Sce2))/b.L0;
            else if(p.fail_mode=="energy")b.sc=(b.Gc*m.area/(b.s0*Sce3))/std::sqrt(std::max(b.ce,std::numeric_limits<double>::min()));
            else throw std::runtime_error("Unsupported failure mode");
            if(b.sc<=b.s0)b.sc=b.s0*(1+1e-6);
        } else if(p.damage=="brittle"||p.damage=="none")b.sc=std::sqrt(Q);
        else throw std::runtime_error("Unsupported damage model");
        sum_scstretch+=b.sc_stretch;++ns;
        if(p.contact){
            b.ds=std::min(p.contact_ds_frac*b.L0,1.35*m.dx);
            b.csr=p.contact_factor*m.cb*m.volume*b.fac;
        }
        double stiffness=b.cf/b.L0;
        if(p.contact)stiffness+=b.csr/b.ds;
        ksum[b.i]+=stiffness;ksum[b.j]+=stiffness;
    }
    double kmax_stiff=0;
    for(int i=m.nbnd;i<m.nbnd+m.Nint;++i)kmax_stiff=std::max(kmax_stiff,ksum[i]);
    if(kmax_stiff<=0)throw std::runtime_error("No physical stiffness");
    m.dt_crit=std::sqrt(2*p.rho/kmax_stiff);
    m.dt=p.safety*m.dt_crit;
    const double c0=std::sqrt(p.E/p.rho);
    if(p.time_mode=="absolute")m.final_t=p.t_total;
    else if(p.time_mode=="transits")m.final_t=p.n_transits*p.L/c0;
    else if(p.time_mode=="tfail"){
        double sref=p.damage=="none"?p.sigma_u/p.E:sum_scstretch/ns;
        m.t_ref=sref/std::max(std::abs(p.edot),std::numeric_limits<double>::epsilon());
        m.final_t=p.t_mult*m.t_ref;
    }else throw std::runtime_error("Unsupported time mode");
    if(m.final_t<=0)throw std::runtime_error("Simulation end time must be positive");
    m.nt=std::max<std::int64_t>(1,static_cast<std::int64_t>(std::ceil(m.final_t/m.dt)));
    if(m.nt>300000000)throw std::runtime_error("Too many timesteps; check parameters");
    m.final_t=m.nt*m.dt;
    std::size_t breakable=0,ngg=0,ngp=0;
    for(const auto& b:m.bonds){if(b.breakable)++breakable;if(!b.interior){if(ghost(b.i)&&ghost(b.j))++ngg;else ++ngp;}}
    std::cout<<"Model: Nphysical="<<m.Nint<<" Ntotal="<<m.Ntot<<" bonds="<<m.bonds.size()
             <<" P-P breakable="<<breakable<<" G-P="<<ngp<<" G-G="<<ngg<<"\n"
             <<"dx="<<m.dx<<" horizon="<<m.delta<<" area="<<m.area
             <<" E_ratio_before_calibration="<<m.E_ratio<<" Sce="<<m.Sce<<"\n"
             <<"dt="<<m.dt<<" dt_crit="<<m.dt_crit<<" steps="<<m.nt
             <<" t_end="<<m.final_t<<" contact="<<(p.contact?"on":"off")<<"\n";
    return m;
}
} // namespace pdcontact
