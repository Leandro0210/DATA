#include "data/cuda_linear_opt.hpp"
#include "data/cpu_ops.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
namespace g=data::inference::cuda;
namespace o=g::opt;
namespace c=data::inference::cpu;
using A=o::LinearAlgorithm;
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
template<class F>void reject(F f){try{f();}catch(const std::invalid_argument&){return;}throw std::runtime_error("expected invalid argument");}
std::vector<float> download(const g::Matrix& x){std::vector<float> v(x.size());x.download(v.data(),v.size());return v;}
void test(std::size_t n,std::size_t in,std::size_t out){
    c::Matrix x(n,in),w(out,in),b(1,out);
    for(std::size_t i=0;i<x.size();++i)x.data()[i]=static_cast<float>(static_cast<int>((i*13+7)%101)-50)/53;
    for(std::size_t i=0;i<w.size();++i)w.data()[i]=static_cast<float>(static_cast<int>((i*17+3)%103)-51)/61;
    for(std::size_t i=0;i<out;++i)b.data()[i]=static_cast<float>(i%5)/17;
    g::Matrix gx(n,in),gw(out,in),gb(1,out),y(n,out);gx.upload(x.data(),x.size());gw.upload(w.data(),w.size());gb.upload(b.data(),b.size());
    g::DeviceTensor wt{gw.data(),2,out,in,gw.size()},bt{gb.data(),1,out,1,out};
    data::inference::TensorView hw{w.data(),2,out,in,w.size()},hb{b.data(),1,out,1,out};
    std::vector<A> algs={A::automatic,A::tile8,A::tile16,A::tile32};if(n==1){algs.push_back(A::warp128);algs.push_back(A::warp256);}
    for(bool bias:{false,true}){
        auto expected=c::linear(x,hw,bias?&hb:nullptr);
        for(auto alg:algs){
            o::linear_into(gx,wt,bias?&bt:nullptr,y,alg);auto v=download(y);
            require(v==download(o::linear(gx,wt,bias?&bt:nullptr,alg)),"repeat mismatch");
            for(std::size_t i=0;i<v.size();++i)require(std::isfinite(v[i])&&std::abs(v[i]-expected.data()[i])<=1e-3f+1e-4f*std::abs(expected.data()[i]),"projection mismatch");
        }
    }
}
int main(){try{
    for(auto n:{1u,3u,17u,33u})for(auto in:{1u,31u,33u,257u})test(n,in,35);
    test(1,1024,256);test(8,256,768);test(17,256,1024);
    g::Matrix x(2,3),w(3,3),y(2,3),bad(1,3);g::DeviceTensor wt{w.data(),2,3,3,9},wrong{w.data(),2,3,2,6};
    reject([&]{o::linear(x,wrong);});reject([&]{o::linear(x,wt,nullptr,A::warp128);});reject([&]{o::linear_into(x,wt,nullptr,bad);});reject([&]{o::linear_into(x,wt,nullptr,x);});reject([&]{o::linear(x,wt,nullptr,static_cast<A>(99));});
    auto moved=std::move(x);reject([&]{o::linear(x,wt);});
    g::synchronize();std::cout<<"PASS: 19 shapes, bias/no-bias, tiles 8/16/32, warp 128/256, automatic, into, repeat, 6 invalid cases\n";return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
