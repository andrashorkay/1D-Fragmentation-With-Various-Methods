#include "contact_pd.hh"
#include <iostream>
#include <stdexcept>
namespace pdcontact {
int launch(int argc,char** argv,MaterialMode mode){
    try{
        if(argc!=2){
            std::cerr<<"Usage: "<<argv[0]<<" path/to/config.ini\n";
            return 2;
        }
        auto p=read_config(argv[1]);
        std::cout<<"Material mode: "<<(mode==MaterialMode::MatlabGenerator?"MATLAB nodal generation + endpoint average":"existing MaterialField interpolation + bond midpoint")<<"\n";
        const auto m=build_model(p,mode);
        run(m);
        return 0;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}
} // namespace pdcontact
