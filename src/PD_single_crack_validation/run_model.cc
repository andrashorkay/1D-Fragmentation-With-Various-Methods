#include "contact_pd.hh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace pdcontact {
namespace fs = std::filesystem;
namespace {
constexpr double PI=3.14159265358979323846;
struct State {
    std::vector<double> u,v,a,f,s,sign,fb;
    double diss=0, work=0, power_prev=0, asym=0;
};
struct Frags {
    std::vector<double> raw_cuts, cuts, sizes;
    std::size_t nraw=0;
    double debris=0;
};
struct Diagnostics {
    double ke=0, se=0, sepp=0, segp=0, segg=0;
    double contact=0, d=0, work=0, total=0, residual=0, reaction_l=0,reaction_r=0;
    int ncontact=0, raw=0, filtered=0, nfrag_phi=0;
    double debris=0,maxs=-std::numeric_limits<double>::infinity();
};
struct Output {
    std::ofstream results, cuts,summary,events;
    fs::path path;
    double initial_total=0;
    std::vector<double> diss_snapshots;
    std::size_t count=0;
};
void prescribe_ghosts(const Model& m,State& st,double t){
    const auto& p=m.p;
    for(int i=0;i<m.Ntot;++i){
        if(i>=m.nbnd && i<m.nbnd+m.Nint)continue;
        const double x=m.X[i];
        if(p.load=="fixedleft_free"){
            // Left ghosts are clamped; right ghosts have no bonds and are inactive.
            st.u[i]=0.;
            st.v[i]=0.;
        }else if(p.load=="strainrate"){
            st.u[i]=(p.eps0+p.edot*t)*(x-p.L/2);
            st.v[i]=p.edot*(x-p.L/2);
        }else if(p.load=="endpull"||p.load=="pullright"){
            const double sg=p.load=="endpull"?(x>p.L/2?1:-1):(x>p.L/2?1:0);
            double r=1,R=t;
            if(p.t_ramp>0){
                if(t<p.t_ramp){r=0.5*(1-std::cos(PI*t/p.t_ramp));R=0.5*t-(p.t_ramp/(2*PI))*std::sin(PI*t/p.t_ramp);}
                else R=t-0.5*p.t_ramp;
            }
            st.u[i]=sg*p.v_end*R;
            st.v[i]=sg*p.v_end*r;
        }else throw std::runtime_error("Unsupported load.mode: "+p.load);
    }
}
void force_step(const Model& m,State& st){
    std::fill(st.f.begin(),st.f.end(),0.0);
    for(std::size_t n=0;n<m.bonds.size();++n){
        const auto& b=m.bonds[n];
        const double yj=m.X[b.j]+st.u[b.j],yi=m.X[b.i]+st.u[b.i];
        const double diff=yj-yi;
        const double sg=(diff>0)?1:(diff<0?-1:0);
        const double s=(std::abs(diff)-b.L0)/b.L0;
        double fb=b.beta*b.cf*s*sg;
        if(m.p.contact){
            const double penetration=b.L0*(1+s)-b.ds;
            if(penetration<0)fb+=b.csr*penetration/b.ds*sg;
        }
        st.s[n]=s;st.sign[n]=sg;st.fb[n]=fb;
        st.f[b.i]+=fb;st.f[b.j]-=fb;
    }
    double maxf=0,sum=0;
    for(double f:st.f){maxf=std::max(maxf,std::abs(f));sum+=f;}
    if(maxf>0)st.asym=std::max(st.asym,std::abs(sum)/maxf);
    for(int i=m.nbnd;i<m.nbnd+m.Nint;++i)st.a[i]=st.f[i]/m.p.rho;
}
Frags fragments(const Model& m){
    Frags f;
    std::vector<int> diff(m.Nint+1,0);
    for(const auto& b:m.bonds){
        if(!b.interior || b.beta<=m.p.beta_tol)continue;
        const int i=b.i-m.nbnd,j=b.j-m.nbnd;
        ++diff[i];--diff[j];
    }
    int cover=0;
    for(int i=0;i<m.Nint-1;++i){
        cover+=diff[i];
        if(cover==0)f.raw_cuts.push_back((i+1)*m.dx);
    }
    f.nraw=f.raw_cuts.size()+1;
    const double threshold=m.p.min_size>0?m.p.min_size:m.delta;
    double last=0;
    for(double x:f.raw_cuts)if(threshold<=0||x-last>=threshold){f.cuts.push_back(x);last=x;}
    while(!f.cuts.empty() && m.p.L-f.cuts.back()<threshold)f.cuts.pop_back();
    last=0;
    for(double x:f.cuts){f.sizes.push_back(x-last);last=x;}
    f.sizes.push_back(m.p.L-last);
    std::vector<double> raw_sizes;
    last=0;
    for(double x:f.raw_cuts){raw_sizes.push_back(x-last);last=x;}
    raw_sizes.push_back(m.p.L-last);
    for(double x:raw_sizes)if(x<threshold)f.debris+=x/m.p.L;
    return f;
}
Diagnostics compute_diagnostics(const Model& m,const State& s,double t,std::vector<double>* phi_out=nullptr){
    Diagnostics out;
    const double vol=m.volume;
    std::vector<double> num(m.Ntot,0),den(m.Ntot,0);
    for(int i=m.nbnd;i<m.nbnd+m.Nint;++i)out.ke+=0.5*m.p.rho*vol*s.v[i]*s.v[i];
    for(std::size_t n=0;n<m.bonds.size();++n){
        const auto& b=m.bonds[n];
        double ee=b.ce*b.beta*s.s[n]*s.s[n];
        out.se+=ee;
        const bool gi=b.i<m.nbnd||b.i>=m.nbnd+m.Nint;
        const bool gj=b.j<m.nbnd||b.j>=m.nbnd+m.Nint;
        if(!gi && !gj)out.sepp+=ee;
        else if(gi && gj)out.segg+=ee;
        else out.segp+=ee;
        if(m.p.contact){
            double pen=b.L0*(1+s.s[n])-b.ds;
            if(pen<0){
                const double ec=0.5*b.csr*pen*pen/b.ds*vol;
                out.contact+=ec;
                ++out.ncontact;
            }
        }
        const double w=vol*b.fac;
        num[b.i]+=b.beta*w;num[b.j]+=b.beta*w;
        den[b.i]+=w;den[b.j]+=w;
        if(b.beta>0)out.maxs=std::max(out.maxs,s.s[n]);
    }
    out.se+=out.contact;
    if(phi_out){
        phi_out->assign(m.Nint,0);
        for(int i=0;i<m.Nint;++i){
            const int j=i+m.nbnd;
            (*phi_out)[i]=1-num[j]/std::max(den[j],std::numeric_limits<double>::epsilon());
        }
        out.nfrag_phi=1;
        for(int i=1;i<m.Nint;++i)
            if((*phi_out)[i]>=m.p.phi_thresh && (*phi_out)[i-1]<m.p.phi_thresh)++out.nfrag_phi;
    }
    out.d=s.diss;out.work=s.work;
    const auto fr=fragments(m);
    out.raw=static_cast<int>(fr.nraw);out.filtered=static_cast<int>(fr.sizes.size());out.debris=fr.debris;
    for(int i=0;i<m.nbnd;++i)out.reaction_l+=s.f[i];
    for(int i=m.nbnd+m.Nint;i<m.Ntot;++i)out.reaction_r+=s.f[i];
    out.reaction_l*=-vol;out.reaction_r*=-vol;
    out.total=out.ke+out.se+out.d;
    (void)t;
    return out;
}
void write_points(const Model& m,const State& st,const std::vector<double>& phi,const fs::path& dir,
                  std::int64_t step,double t){
    fs::create_directories(dir);
    std::ostringstream name;name<<"points_"<<std::setw(9)<<std::setfill('0')<<step<<".out";
    std::ofstream f(dir/name.str());
    f<<"# step time point_id x current_x displacement velocity acceleration damage strain stress\n"
     <<std::scientific<<std::setprecision(17);
    // Node-centred nonlocal stress diagnostic: 0.5*sum(f_ij*reference separation).
    // Strain: reference-space displacement gradient, not MATLAB's output (MATLAB saves U,V,PHI only).
    std::vector<double> stress(m.Nint,0);
    for(std::size_t k=0;k<m.bonds.size();++k){
        const auto& b=m.bonds[k];
        const double q=0.5*st.fb[k]*b.L0;
        if(b.i>=m.nbnd&&b.i<m.nbnd+m.Nint)stress[b.i-m.nbnd]+=q;
        if(b.j>=m.nbnd&&b.j<m.nbnd+m.Nint)stress[b.j-m.nbnd]+=q;
    }
    for(int i=0;i<m.Nint;++i){
        const int j=m.nbnd+i;
        const int ia=m.nbnd+std::max(0,i-1),ib=m.nbnd+std::min(m.Nint-1,i+1);
        const double strain=(st.u[ib]-st.u[ia])/(m.X[ib]-m.X[ia]);
        f<<step<<" "<<t<<" "<<i<<" "<<(m.X[j]-m.p.L/2)<<" "
         <<(m.X[j]-m.p.L/2+st.u[j])<<" "<<st.u[j]<<" "<<st.v[j]<<" "<<st.a[j]<<" "
         <<phi[i]<<" "<<strain<<" "<<stress[i]<<"\n";
    }
}
void write_snapshot(const Model& m,const State& st,Output& o,std::int64_t step,double t){
    std::vector<double> phi;
    auto d=compute_diagnostics(m,st,t,&phi);
    if(o.count==0)o.initial_total=d.total;
    d.residual=d.total-o.initial_total-d.work;
    const auto fr=fragments(m);
    const auto prec=std::setprecision(17);
    o.results<<std::scientific<<prec
        <<step<<" "<<t<<" "<<d.ke<<" "<<d.se<<" "<<d.sepp<<" "<<d.segp<<" "<<d.segg<<" "
        <<d.contact<<" "<<d.d<<" "<<d.total<<" "<<d.work<<" "<<d.residual<<" "
        <<d.reaction_l<<" "<<d.reaction_r<<" "<<d.filtered<<" "<<d.raw<<" "<<d.ncontact
        <<" "<<d.debris<<" "<<d.nfrag_phi<<" "<<d.maxs<<"\n";
    o.cuts<<step<<" "<<t<<" "<<fr.sizes.size()<<" "<<fr.nraw<<" "<<fr.debris<<"\n";
    o.diss_snapshots.push_back(d.d);
    if(m.p.save_points)write_points(m,st,phi,o.path/"fields",step,t);
    ++o.count;
    if(m.p.verbose && (o.count%std::max(1,m.p.n_print)==0||step==m.nt))
        std::cout<<"snapshot "<<o.count<<" step "<<step<<" t="<<t*1e6<<"us"
                 <<" fragments="<<d.filtered<<" raw="<<d.raw<<" energy_error="<<d.residual<<"\n";
}
void write_end(const Model& m,const State& st,const Output& o,std::int64_t step,double t){
    const auto fr=fragments(m);
    std::ofstream f(o.path/"raw_fragments.out");
    f<<"# step time x_left x_right centre size\n"<<std::scientific<<std::setprecision(17);
    double last=0;
    for(double cut:fr.raw_cuts){
        f<<step<<" "<<t<<" "<<(last-m.p.L/2)<<" "<<(cut-m.p.L/2)<<" "
         <<(0.5*(last+cut)-m.p.L/2)<<" "<<(cut-last)<<"\n";
        last=cut;
    }
    f<<step<<" "<<t<<" "<<(last-m.p.L/2)<<" "<<m.p.L/2<<" "
     <<(0.5*(last+m.p.L)-m.p.L/2)<<" "<<(m.p.L-last)<<"\n";
    std::ofstream s(o.path/"summary.out");
    const auto d=compute_diagnostics(m,st,t);
    s<<std::scientific<<std::setprecision(17)
     <<"steps "<<step<<"\nfinal_time "<<t<<"\nfragments "<<fr.sizes.size()
     <<"\nraw_fragments "<<fr.nraw<<"\ndebris_fraction "<<fr.debris
     <<"\nkinetic_energy "<<d.ke<<"\nelastic_energy "<<d.se
     <<"\nelastic_PP "<<d.sepp<<"\nelastic_GP "<<d.segp<<"\nelastic_GG "<<d.segg
     <<"\ncontact_energy "<<d.contact<<"\nfracture_energy "<<d.d
     <<"\nexternal_work "<<d.work<<"\nforce_antisymmetry "<<st.asym<<"\n";
}
}
void run(const Model& m){
    const auto& p=m.p;
    fs::path path=p.output_dir;
    if(fs::exists(path) && !fs::is_empty(path))
        throw std::runtime_error("Refusing to overwrite nonempty output directory: "+path.string());
    fs::create_directories(path);
    std::ofstream config(path/"model_used.dat");
    config<<std::scientific<<std::setprecision(17)
          <<"L "<<p.L<<"\narea "<<m.area<<"\ndx "<<m.dx<<"\nhorizon "<<m.delta<<"\n"
          <<"Nint "<<m.Nint<<"\nNtot "<<m.Ntot<<"\nnbnd "<<m.nbnd
          <<"\nE "<<p.E<<"\nrho "<<p.rho<<"\nsigma_reference "<<p.sigma_u
          <<"\nGc_reference "<<p.G0<<"\ncontact_on "<<p.contact
          <<"\ncontact_factor "<<p.contact_factor<<"\ncontact_ds_frac "<<p.contact_ds_frac
          <<"\nstrain_rate "<<p.edot<<"\nbond_law "<<p.damage
          <<"\nfield_file "<<p.field_file<<"\n";
    std::ofstream nodal(path/"material_nodes.out");
    nodal<<"# x_centered sigma_c G_c\n"<<std::scientific<<std::setprecision(17);
    for(int i=0;i<m.Ntot;++i)nodal<<m.X[i]-p.L/2<<" "<<m.sig_node[i]<<" "<<m.gc_node[i]<<"\n";
    nodal.close();config.close();
    Output o;
    o.path=path;
    o.results.open(path/"results.out");o.cuts.open(path/"fragments.out");
    o.results<<"# step time kinetic_energy elastic_energy elastic_PP elastic_GP elastic_GG contact_energy fracture_energy total_energy external_work energy_balance_residual reaction_left reaction_right num_fragments raw_num_fragments ncontact debris_fraction nfrag_phi max_stretch\n";
    o.cuts<<"# step time num_fragments raw_num_fragments debris_fraction\n";
    if(p.save_events){
        o.events.open(path/"bond_events.out");
        o.events<<"# step time event i j x_midpoint bond_type\n";
    }
    State st;
    const int N=m.Ntot;
    st.u.assign(N,0);st.v.assign(N,0);st.a.assign(N,0);st.f.assign(N,0);
    st.s.resize(m.bonds.size());st.sign.resize(m.bonds.size());st.fb.resize(m.bonds.size());
    if(p.load=="strainrate"){
        for(int i=0;i<N;++i){
            st.v[i]=p.edot*(m.X[i]-p.L/2);
            st.u[i]=p.eps0*(m.X[i]-p.L/2);
        }
    }else if(p.load=="fixedleft_free"){
        // Uniform initial expansion velocity measured from the fixed left end.
        // The initial kinetic energy drives fracture; no work is injected later.
        for(int i=m.nbnd;i<m.nbnd+m.Nint;++i)
            st.v[i]=p.edot*m.X[i];
    }else if(p.load!="endpull"&&p.load!="pullright")throw std::runtime_error("Unsupported loading mode");
    prescribe_ghosts(m,st,0.0);
    // Model is copied so bond beta and maximum stretch can evolve.
    Model evolving=m;
    force_step(evolving,st);
    for(int i=0;i<m.nbnd;++i)st.power_prev-=st.f[i]*st.v[i]*m.volume;
    for(int i=m.nbnd+m.Nint;i<N;++i)st.power_prev-=st.f[i]*st.v[i]*m.volume;
    std::vector<std::int64_t> saves;
    saves.reserve(p.n_save+2);
    for(int i=0;i<p.n_save;++i)
        saves.push_back(static_cast<std::int64_t>(std::llround(static_cast<long double>(m.nt)*i/(p.n_save-1))));
    saves.push_back(m.nt);
    std::sort(saves.begin(),saves.end());saves.erase(std::unique(saves.begin(),saves.end()),saves.end());
    std::size_t next=0;
    write_snapshot(evolving,st,o,0,0.0);
    next=1;
    std::vector<double> vh(N,0.0);
    std::int64_t last_step=0;
    auto start=std::chrono::steady_clock::now();
    for(std::int64_t step=1;step<=m.nt;++step){
        const double t=step*m.dt;
        for(int i=m.nbnd;i<m.nbnd+m.Nint;++i){
            vh[i]=st.v[i]+0.5*m.dt*st.a[i];
            st.u[i]+=m.dt*vh[i];
        }
        prescribe_ghosts(evolving,st,t);
        // Compute new stretches BEFORE the damage update.
        for(std::size_t n=0;n<evolving.bonds.size();++n){
            const auto& b=evolving.bonds[n];
            const double dy=(evolving.X[b.j]+st.u[b.j])-(evolving.X[b.i]+st.u[b.i]);
            st.s[n]=(std::abs(dy)-b.L0)/b.L0;
        }
        for(std::size_t n=0;n<evolving.bonds.size();++n){
            auto& b=evolving.bonds[n];
            if(!b.breakable)continue;
            const double old=b.beta;
            b.smax=std::max(b.smax,st.s[n]);
            double now=old;
            if(p.damage=="brittle"){
                if(b.smax>b.sc)now=0;
            }else if(p.damage=="bilinear"){
                if(p.law=="triangular"){
                    if(b.smax>b.s0)now=b.s0*(b.sc-b.smax)/(b.smax*(b.sc-b.s0));
                }else if(p.law=="secant_quadratic") now=(b.sc-b.smax)/(b.sc-b.s0);
                else throw std::runtime_error("Unsupported softening law");
                now=std::min(old,std::clamp(now,0.0,1.0));
            }
            if(p.save_events){
                const auto ev=[&](const char* name){
                    o.events<<step<<" "<<std::setprecision(17)<<t<<" "<<name<<" "<<b.i<<" "<<b.j<<" "
                    <<(0.5*(evolving.X[b.i]+evolving.X[b.j])-p.L/2)<<" "<<(b.interior?"PP":"GP")<<"\n";
                };
                if(old==1.0 && now<1.0)ev("softening_started");
                if(old>0 && now==0)ev("fully_broken");
            }
            st.diss+=b.ce*(old-now)*st.s[n]*st.s[n];
            b.beta=now;
        }
        force_step(evolving,st);
        for(int i=m.nbnd;i<m.nbnd+m.Nint;++i)st.v[i]=vh[i]+0.5*m.dt*st.a[i];
        double power=0;
        for(int i=0;i<m.nbnd;++i)power-=st.f[i]*st.v[i]*m.volume;
        for(int i=m.nbnd+m.Nint;i<N;++i)power-=st.f[i]*st.v[i]*m.volume;
        st.work+=0.5*m.dt*(st.power_prev+power);
        st.power_prev=power;
        last_step=step;
        if(next<saves.size()&&saves[next]==step){
            write_snapshot(evolving,st,o,step,t);
            ++next;
            if(p.stop_on_saturation && st.diss>0 && o.diss_snapshots.size()>static_cast<std::size_t>(p.n_static)){
                auto j=o.diss_snapshots.size()-1;
                if(o.diss_snapshots[j-p.n_static]>0 &&
                   (st.diss-o.diss_snapshots[j-p.n_static])<=p.static_tol*st.diss){
                    std::cout<<"Stopped after dissipation saturation at "<<t*1e6<<" us\n";
                    break;
                }
            }
        }
    }
    if(next<saves.size() && (saves[next-1]!=last_step))write_snapshot(evolving,st,o,last_step,last_step*m.dt);
    write_end(evolving,st,o,last_step,last_step*m.dt);
    auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<"Completed "<<last_step<<" steps in "<<elapsed<<" seconds; output "<<path<<"\n";
}
} // namespace pdcontact
