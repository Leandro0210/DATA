#include "data/cuda_linear_opt.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
namespace g=data::inference::cuda;
namespace o=g::opt;
using A=o::LinearAlgorithm;
using data::inference::LayerTensor;
using Clock=std::chrono::steady_clock;
struct Op{std::string name;g::DeviceTensor w,b;bool bias;};
struct Variant{const char* name;A alg;bool naive;};
std::vector<float> download(const g::Matrix& x){std::vector<float> v(x.size());x.download(v.data(),v.size());return v;}
std::uint64_t digest(const std::vector<float>& v){std::uint64_t h=14695981039346656037ULL;for(float f:v){std::uint32_t b;std::memcpy(&b,&f,4);for(unsigned i=0;i<4;++i){h^=(b>>(8*i))&255u;h*=1099511628211ULL;}}return h;}
int main(int argc,char** argv){try{
    if(argc!=3)throw std::invalid_argument("usage: data_cuda_linear_benchmark WEIGHTS CAPTURE.f32");
    static_assert(sizeof(float)==4,"FP32 required");const std::uint32_t one=1;if(*reinterpret_cast<const unsigned char*>(&one)!=1)throw std::runtime_error("little-endian host required");
    auto host=data::inference::ModelWeights::load(argv[1]);g::DeviceWeights w(host);
    if(w.config().d_model!=256||w.config().vocab_size!=1024)throw std::invalid_argument("expected base model");
    auto op=[&](const char* name,LayerTensor wt,LayerTensor bt){return Op{name,w.layer(0,wt),w.layer(0,bt),true};};
    const std::vector<Op> ops={op("qkv",LayerTensor::qkv_weight,LayerTensor::qkv_bias),op("projection",LayerTensor::proj_weight,LayerTensor::proj_bias),op("fc1",LayerTensor::fc1_weight,LayerTensor::fc1_bias),op("fc2",LayerTensor::fc2_weight,LayerTensor::fc2_bias),{"vocab",w.token_embedding(),{},false}};
    std::ofstream capture(argv[2],std::ios::binary|std::ios::trunc);if(!capture)throw std::runtime_error("capture open failed");
    std::cout<<"operation,prompt,in,out,algorithm,round,warmup,ns,values,max_abs,max_fraction,output_fnv64\n"<<std::setprecision(std::numeric_limits<double>::max_digits10);
    for(const auto& p:ops)for(auto n:{1u,8u,64u,192u}){
        const auto in=p.w.cols,out=p.w.rows;g::Matrix x(n,in);std::vector<float> inputs(x.size());
        for(std::size_t i=0;i<inputs.size();++i)inputs[i]=static_cast<float>(static_cast<int>((i*17+13)%127)-63)/64.0f;
        x.upload(inputs.data(),inputs.size());const auto* bias=p.bias?&p.b:nullptr;
        const auto ref=download(g::linear(x,p.w,bias));
        std::vector<Variant> variants={{"naive",A::automatic,true}};
        if(n==1){variants.push_back({"warp128",A::warp128,false});variants.push_back({"warp256",A::warp256,false});}
        else{variants.push_back({"tile8",A::tile8,false});variants.push_back({"tile16",A::tile16,false});variants.push_back({"tile32",A::tile32,false});}
        std::vector<std::vector<float>> first(variants.size());
        for(unsigned r=0;r<12;++r)for(std::size_t k=0;k<variants.size();++k){
            const auto idx=(k+r)%variants.size();const auto& v=variants[idx];g::synchronize();
            const auto t0=Clock::now();auto y=v.naive?g::linear(x,p.w,bias):o::linear(x,p.w,bias,v.alg);g::synchronize();const auto t1=Clock::now();
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count();if(ns<=0)throw std::runtime_error("nonpositive timing");
            auto actual=download(y);double ma=0,mf=0;
            for(std::size_t i=0;i<actual.size();++i){const double a=actual[i],b=ref[i],e=std::abs(a-b),f=e/(.001+.0001*std::abs(b));if(!std::isfinite(a)||!std::isfinite(b)||f>1)throw std::runtime_error("linear numerical error");ma=std::max(ma,e);mf=std::max(mf,f);}
            if(r==0){first[idx]=actual;capture.write(reinterpret_cast<const char*>(actual.data()),static_cast<std::streamsize>(actual.size()*4));if(!capture)throw std::runtime_error("capture write failed");}
            else if(std::memcmp(first[idx].data(),actual.data(),actual.size()*4)!=0)throw std::runtime_error("non-deterministic output");
            std::cout<<p.name<<','<<n<<','<<in<<','<<out<<','<<v.name<<','<<r<<','<<(r<2?1:0)<<','<<ns<<','<<actual.size()<<','<<ma<<','<<mf<<','<<digest(actual)<<'\n';
        }
    }
    capture.close();if(!capture)throw std::runtime_error("capture close failed");g::synchronize();return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
