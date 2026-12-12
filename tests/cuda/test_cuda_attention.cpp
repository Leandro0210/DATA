#include "data/cuda_attention.hpp"
#include "data/cpu_ops.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
namespace gpu=data::inference::cuda;
namespace ref=data::inference::cpu;
namespace {
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
template<class F>void rejects(F f){bool ok=false;try{f();}catch(const std::invalid_argument&){ok=true;}require(ok,"expected invalid_argument");}
gpu::Matrix upload(const ref::Matrix& x){gpu::Matrix y(x.rows(),x.cols());y.upload(x.data(),x.size());return y;}
std::vector<float> download(const gpu::Matrix& x){std::vector<float> y(x.size());x.download(y.data(),y.size());return y;}
void compare(const gpu::Matrix& a,const ref::Matrix& b){
    require(a.rows()==b.rows()&&a.cols()==b.cols(),"attention shape");auto x=download(a);
    for(std::size_t i=0;i<x.size();++i)require(std::isfinite(x[i])&&std::abs(x[i]-b.data()[i])<=1e-3f+1e-4f*std::abs(b.data()[i]),"attention mismatch");
}
void analytic(){
    ref::Matrix qkv(4,12);
    for(std::size_t t=0;t<4;++t)for(std::size_t c=0;c<4;++c)qkv.row(t)[8+c]=static_cast<float>(2*t+10*c);
    auto x=upload(qkv);
    for(auto w:{0u,1u,2u,8u}){
        ref::Matrix expected(4,4);
        for(std::size_t t=0;t<4;++t){const auto first=w&&t>=w?t-w+1:0;for(std::size_t c=0;c<4;++c)expected.row(t)[c]=static_cast<float>(first+t+10*c);}
        compare(gpu::causal_attention(x,2,w),expected);
    }
    // Large finite scores: exp without subtract-max would overflow.
    ref::Matrix stable(2,3);stable.row(0)[0]=100;stable.row(0)[1]=100;stable.row(0)[2]=3;
    stable.row(1)[0]=100;stable.row(1)[1]=99;stable.row(1)[2]=-9;
    ref::Matrix expected(2,1);expected.row(0)[0]=expected.row(1)[0]=3;
    compare(gpu::causal_attention(upload(stable),1),expected);
}
void test_case(std::size_t n,std::size_t heads,std::size_t hd,std::size_t window){
    const auto d=heads*hd;ref::Matrix qkv(n,3*d);
    for(std::size_t i=0;i<qkv.size();++i)qkv.data()[i]=static_cast<float>(static_cast<int>((i*17+3)%97)-48)/32;
    auto x=upload(qkv);auto y=gpu::causal_attention(x,heads,window);
    compare(y,ref::causal_attention(qkv,heads,window));
    require(download(y)==download(gpu::causal_attention(x,heads,window)),"non-deterministic attention");
    if(n>1){
        ref::Matrix prefix(n/2,3*d);std::copy_n(qkv.data(),prefix.size(),prefix.data());
        auto short_y=download(gpu::causal_attention(upload(prefix),heads,window));auto full_y=download(y);
        require(std::equal(short_y.begin(),short_y.end(),full_y.begin()),"future token influences prefix");
    }
}
}
int main(){try{
    analytic();
    for(auto n:{1u,3u,17u,257u})for(auto w:{0u,1u,8u})test_case(n,3,5,w);
    test_case(9,4,64,8);
    gpu::Matrix bad(2,7);rejects([&]{gpu::causal_attention(bad,1);});
    gpu::Matrix x(2,12);rejects([&]{gpu::causal_attention(x,0);});rejects([&]{gpu::causal_attention(x,3);});
    auto moved=std::move(x);rejects([&]{gpu::causal_attention(x,2);});
    gpu::synchronize();std::cout<<"PASS: analytic causal/window masking, stable softmax, 13 shape/window cases, prefix invariance, repeats, 4 invalid inputs\n";return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
