#include "data/weights.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc,char** argv) {
    try {
        if(argc!=2 && !(argc==4 && std::string(argv[2])=="--roundtrip")) throw std::invalid_argument("usage: data_weights_info WEIGHTS [--roundtrip NEW_FILE]");
        const auto m=data::inference::ModelWeights::load(argv[1]);
        if(argc==4) {
            if(std::filesystem::exists(argv[3])) throw std::runtime_error("roundtrip destination already exists");
            std::ofstream out(argv[3],std::ios::binary); if(!out) throw std::runtime_error("cannot create roundtrip file");
            m.write(out); out.close(); if(!out) throw std::runtime_error("roundtrip close failed");
        }
        const auto& c=m.config();
        std::cout<<"{\"config\":{\"vocab_size\":"<<c.vocab_size<<",\"d_model\":"<<c.d_model<<",\"n_layers\":"<<c.n_layers
            <<",\"n_heads\":"<<c.n_heads<<",\"context\":"<<c.context<<",\"conv_width\":"<<c.conv_width<<",\"window\":"<<c.window
            <<"},\"parameters\":"<<m.parameter_count()<<",\"bytes\":"<<m.file_bytes()<<",\"tensors\":[";
        for(std::size_t i=0;i<m.specs().size();++i) {
            const auto& s=m.specs()[i]; if(i) std::cout<<',';
            std::cout<<"{\"name\":\""<<s.name<<"\",\"shape\":["<<s.rows;
            if(s.rank==2) std::cout<<','<<s.cols;
            std::cout<<"],\"offset_bytes\":"<<36ULL+4ULL*s.offset<<",\"bytes\":"<<4ULL*s.count<<'}';
        }
        std::cout<<"]}\n"; return 0;
    } catch(const std::exception& e) { std::cerr<<"TLLM error: "<<e.what()<<'\n'; return 1; }
}
