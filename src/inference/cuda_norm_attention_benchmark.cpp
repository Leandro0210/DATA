#include "data/cuda_norm_attention_opt.hpp"
#include "data/cuda_attention.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
namespace g=data::inference::cuda;
namespace o=g::opt;
using data::inference::LayerTensor;
using Clock=std::chrono::steady_clock;
struct Variant{const char* name;bool naive;};
std::vector<float> download(const g::Matrix& x){std::vector<float> v(x.size());x.download(v.data(),v.size());return v;}
std::uint64_t digest(const std::vector<float>& v){std::uint64_t h=14695981039346656037ULL;for(float f:v){std::uint32_t b;std::memcpy(&b,&f,4);for(unsigned i=0;i<4;++i){h^=(b>>(8*i))&255u;h*=1099511628211ULL;}}return h;}
int main(int argc,char** argv){try{
    if(argc!=3)throw std::invalid_argument("usage: data_cuda_norm_attention_benchmark WEIGHTS CAPTURE.f32");
    static_assert(sizeof(float)==4,"FP32 required");const std::uint32_t one=1;if(*reinterpret_cast<const unsigned char*>(&one)!=1)throw std::runtime_error("little-endian host required");
    auto host=data::inference::ModelWeights::load(argv[1]);g::DeviceWeights w(host);
    if(w.config().d_model!=256||w.config().vocab_size!=1024)throw std::invalid_argument("expected base model");
    const auto wt=w.layer(0,LayerTensor::ln1_weight),bt=w.layer(0,LayerTensor::ln1_bias);
    std::ofstream capture(argv[2],std::ios::binary|std::ios::trunc);if(!capture)throw std::runtime_error("capture open failed");
    std::cout<<"operation,prompt,in,out,algorithm,round,warmup,ns,values,max_abs,max_fraction,output_fnv64\n"<<std::setprecision(std::numeric_limits<double>::max_digits10);
    for(const std::string name:{"norm","softmax","attention_full","attention_window128"})for(auto n:{1u,8u,64u,192u,512u}){
        const bool att=name.find("attention")==0;const std::size_t in=att?768:256,out=256,window=name=="attention_window128"?128:0;
        g::Matrix x(n,in);std::vector<float> inputs(x.size());for(std::size_t i=0;i<inputs.size();++i)inputs[i]=float(int((i*17+13)%127)-63)/64.0f;
        x.upload(inputs.data(),inputs.size());
        auto run=[&](bool naive){if(att)return naive?g::causal_attention(x,4,window):o::causal_attention(x,4,window);return naive?g::layer_norm(x,wt,bt):o::layer_norm(x,wt,bt);};
        auto sm=[&](bool naive){if(naive)g::softmax_rows_inplace(x);else o::softmax_rows_inplace(x);};
        std::vector<float> ref;if(name=="softmax"){sm(true);ref=download(x);x.upload(inputs.data(),inputs.size());}else ref=download(run(true));
        const std::vector<Variant> variants={{"naive",true},{"opt",false}};
        std::vector<std::vector<float>> first(variants.size());
        for(unsigned r=0;r<12;++r)for(std::size_t k=0;k<variants.size();++k){
            const auto idx=(k+r)%variants.size();const auto& v=variants[idx];g::synchronize();
            if(name=="softmax")x.upload(inputs.data(),inputs.size());
            const auto t0=Clock::now();std::unique_ptr<g::Matrix> y; if(name=="softmax")sm(v.naive);else y=std::make_unique<g::Matrix>(run(v.naive));g::synchronize();const auto t1=Clock::now();
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count();if(ns<=0)throw std::runtime_error("nonpositive timing");
            auto actual=download(y?*y:x);double ma=0,mf=0;
            for(std::size_t i=0;i<actual.size();++i){const double a=actual[i],b=ref[i],e=std::abs(a-b),f=e/(.001+.0001*std::abs(b));if(!std::isfinite(a)||!std::isfinite(b)||f>1)throw std::runtime_error("linear numerical error");ma=std::max(ma,e);mf=std::max(mf,f);}
            if(r==0){first[idx]=actual;capture.write(reinterpret_cast<const char*>(actual.data()),static_cast<std::streamsize>(actual.size()*4));if(!capture)throw std::runtime_error("capture write failed");}
            else if(std::memcmp(first[idx].data(),actual.data(),actual.size()*4)!=0)throw std::runtime_error("non-deterministic output");
            std::cout<<name<<','<<n<<','<<in<<','<<out<<','<<v.name<<','<<r<<','<<(r<2?1:0)<<','<<ns<<','<<actual.size()<<','<<ma<<','<<mf<<','<<digest(actual)<<'\n';
        }
    }
    capture.close();if(!capture)throw std::runtime_error("capture close failed");g::synchronize();return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
