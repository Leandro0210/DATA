// GPU primitive diagnostic. Attention is a CPU bridge ONLY; never a GPU backend benchmark.
#include "data/cpu_ops.hpp"
#include "data/cuda_ops.hpp"
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
using namespace data::inference;
using namespace data::inference::cuda;
namespace {
void emit(const char* name,const Matrix& x,bool& first) {
    if(!first) std::cout<<',';
    first=false;
    std::cout<<'"'<<name<<"\":{\"shape\":["<<x.rows()<<','<<x.cols()<<"],\"values\":[";
    std::vector<float> host(x.size());x.download(host.data(),host.size());
    for(std::size_t i=0;i<x.size();++i) {
        if(!std::isfinite(host[i])) throw std::runtime_error("nonfinite output");
        if(i) std::cout<<',';
        std::cout<<host[i];
    }
    std::cout<<"]}";
}
}
int main(int argc,char** argv) {
    try {
        if(argc<3) throw std::invalid_argument("usage: data_cuda_ops_probe WEIGHTS TOKEN [TOKEN ...]");
        auto host_weights=ModelWeights::load(argv[1]);
        DeviceWeights m(host_weights);
        {
            std::vector<float> copy(host_weights.parameter_count());
            m.download(copy.data(),copy.size());
            if(m.bytes()!=copy.size()*sizeof(float)||std::memcmp(copy.data(),host_weights.data(),m.bytes())!=0)
                throw std::runtime_error("GPU weight roundtrip mismatch");
        }
        std::vector<std::int32_t> ids;
        for(int i=2;i<argc;++i) {
            std::size_t n=0; const std::string arg=argv[i]; const auto v=std::stoll(arg,&n);
            if(n!=arg.size() || v<0 || v>=m.config().vocab_size) throw std::invalid_argument("invalid token ID");
            ids.push_back(static_cast<std::int32_t>(v));
        }
        auto w=[&](LayerTensor t){return m.layer(0,t);};
        auto project=[&](const Matrix& x,LayerTensor wt,LayerTensor bt){auto b=w(bt);return linear(x,w(wt),&b);};
        bool first=true; std::cout<<std::setprecision(std::numeric_limits<float>::max_digits10)<<'{';
        auto x=embedding(ids,m.token_embedding(),m.position_embedding());emit("embedding",x,first);
        auto n1=layer_norm(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias));emit("ln1",n1,first);
        auto conv=causal_conv(n1,w(LayerTensor::conv_weight),w(LayerTensor::conv_bias));emit("conv",conv,first);
        add_inplace(x,conv);emit("residual1",x,first);
        auto n2=layer_norm(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias));emit("ln2",n2,first);
        auto qkv=project(n2,LayerTensor::qkv_weight,LayerTensor::qkv_bias);emit("qkv",qkv,first);
        cpu::Matrix host_qkv(qkv.rows(),qkv.cols());qkv.download(host_qkv.data(),host_qkv.size());
        auto host_a=cpu::causal_attention(host_qkv,m.config().n_heads,m.config().window);
        Matrix a(host_a.rows(),host_a.cols());a.upload(host_a.data(),host_a.size());
        auto p=project(a,LayerTensor::proj_weight,LayerTensor::proj_bias);emit("projection",p,first);
        add_inplace(x,p);emit("residual2",x,first);
        auto n3=layer_norm(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias));emit("ln3",n3,first);
        auto ff=project(n3,LayerTensor::fc1_weight,LayerTensor::fc1_bias);emit("fc1",ff,first);
        gelu_inplace(ff);emit("gelu",ff,first);
        auto ff2=project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias);emit("fc2",ff2,first);
        add_inplace(x,ff2);emit("residual3",x,first);
        auto nf=layer_norm(x,m.final_norm_weight(),m.final_norm_bias());emit("diagnostic_final_norm",nf,first);
        auto logits=linear(nf,m.token_embedding());emit("diagnostic_tied_projection",logits,first);
        synchronize();std::cout<<"}\n";return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
