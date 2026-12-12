// Diagnostic executable: first block only, not full Transformer inference.
#include "data/cpu_ops_mt.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
using namespace data::inference;
using namespace data::inference::cpu;
namespace {
void emit(const char* name,const Matrix& x,bool& first) {
    if(!first) std::cout<<',';
    first=false;
    std::cout<<'"'<<name<<"\":{\"shape\":["<<x.rows()<<','<<x.cols()<<"],\"values\":[";
    for(std::size_t i=0;i<x.size();++i) {
        if(!std::isfinite(x.data()[i])) throw std::runtime_error("nonfinite output");
        if(i) std::cout<<',';
        std::cout<<x.data()[i];
    }
    std::cout<<"]}";
}
}
int main(int argc,char** argv) {
    try {
        if(argc<4) throw std::invalid_argument("usage: data_cpu_ops_mt_probe WEIGHTS THREADS TOKEN [TOKEN ...]");
        auto m=ModelWeights::load(argv[1]);
        std::size_t consumed=0;const std::string count=argv[2];const auto workers=std::stoll(count,&consumed);
        if(consumed!=count.size()||workers<1||workers>256)throw std::invalid_argument("invalid worker count");
        data::inference::mt::ThreadPool pool(static_cast<std::size_t>(workers));
        data::inference::mt::Ops ops(pool);
        std::vector<std::int32_t> ids;
        for(int i=3;i<argc;++i) {
            std::size_t n=0; const std::string arg=argv[i]; const auto v=std::stoll(arg,&n);
            if(n!=arg.size() || v<0 || v>=m.config().vocab_size) throw std::invalid_argument("invalid token ID");
            ids.push_back(static_cast<std::int32_t>(v));
        }
        auto w=[&](LayerTensor t){return m.layer(0,t);};
        auto project=[&](const Matrix& x,LayerTensor wt,LayerTensor bt){auto b=w(bt);return ops.linear(x,w(wt),&b);};
        bool first=true; std::cout<<std::setprecision(std::numeric_limits<float>::max_digits10)<<'{';
        auto x=ops.embedding(ids,m.token_embedding(),m.position_embedding());emit("embedding",x,first);
        auto n1=ops.layer_norm(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias));emit("ln1",n1,first);
        auto conv=ops.causal_conv(n1,w(LayerTensor::conv_weight),w(LayerTensor::conv_bias));emit("conv",conv,first);
        ops.add_inplace(x,conv);emit("residual1",x,first);
        auto n2=ops.layer_norm(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias));emit("ln2",n2,first);
        auto qkv=project(n2,LayerTensor::qkv_weight,LayerTensor::qkv_bias);emit("qkv",qkv,first);
        auto a=ops.causal_attention(qkv,m.config().n_heads,m.config().window);emit("attention",a,first);
        auto p=project(a,LayerTensor::proj_weight,LayerTensor::proj_bias);emit("projection",p,first);
        ops.add_inplace(x,p);emit("residual2",x,first);
        auto n3=ops.layer_norm(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias));emit("ln3",n3,first);
        auto ff=project(n3,LayerTensor::fc1_weight,LayerTensor::fc1_bias);emit("fc1",ff,first);
        ops.gelu_inplace(ff);emit("gelu",ff,first);
        auto ff2=project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias);emit("fc2",ff2,first);
        ops.add_inplace(x,ff2);emit("residual3",x,first);
        auto nf=ops.layer_norm(x,m.final_norm_weight(),m.final_norm_bias());emit("diagnostic_final_norm",nf,first);
        auto logits=ops.linear(nf,m.token_embedding());emit("diagnostic_tied_projection",logits,first);
        std::cout<<"}\n";return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
