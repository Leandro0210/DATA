#include "data/cuda_ops.hpp"
#include "data/cpu_ops.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
using namespace data::inference;
namespace gpu=data::inference::cuda;
namespace ref=data::inference::cpu;
namespace {
void require(bool b,const char* msg){if(!b) throw std::runtime_error(msg);}
template<class F> void rejects(F f){bool ok=false;try{f();}catch(const std::invalid_argument&){ok=true;}catch(const std::out_of_range&){ok=true;}catch(const std::overflow_error&){ok=true;}require(ok,"expected validation failure");}
struct Weights {
    std::vector<float> host;
    gpu::Buffer device;
    std::size_t rank,rows,cols;
    Weights(std::size_t r,std::size_t c,std::size_t rk):host(r*c),device(r*c),rank(rk),rows(r),cols(c){
        for(std::size_t i=0;i<host.size();++i) host[i]=static_cast<float>(static_cast<int>((i*13+5)%37)-18)/32.0f;
        device.upload(host.data(),host.size());
    }
    TensorView cpu() const{return {host.data(),rank,rows,cols,host.size()};}
    gpu::DeviceTensor cuda() const{return {device.data(),rank,rows,cols,host.size()};}
};
gpu::Matrix upload(const ref::Matrix& x){gpu::Matrix y(x.rows(),x.cols());y.upload(x.data(),x.size());return y;}
void compare(const gpu::Matrix& x,const ref::Matrix& y){
    require(x.rows()==y.rows()&&x.cols()==y.cols(),"shape");std::vector<float> a(x.size());x.download(a.data(),a.size());
    for(std::size_t i=0;i<a.size();++i) require(std::isfinite(a[i])&&std::abs(a[i]-y.data()[i])<=1e-3f+1e-4f*std::abs(y.data()[i]),"numeric mismatch");
}
void test_ops(std::size_t n,std::size_t d,std::size_t width){
    Weights tw(19,d,2),pw(16,d,2),normw(d,1,1),normb(d,1,1),convw(d,width,2),convb(d,1,1),linearw(37,d,2),linearb(37,1,1);
    std::vector<std::int32_t> ids(n);for(std::size_t i=0;i<n;++i)ids[i]=static_cast<std::int32_t>((i*7)%19);
    auto x=gpu::embedding(ids,tw.cuda(),pw.cuda(),2);auto r=ref::embedding(ids,tw.cpu(),pw.cpu(),2);compare(x,r);
    auto z=gpu::layer_norm(x,normw.cuda(),normb.cuda());auto rz=ref::layer_norm(r,normw.cpu(),normb.cpu());compare(z,rz);
    auto c=gpu::causal_conv(z,convw.cuda(),convb.cuda());auto rc=ref::causal_conv(rz,convw.cpu(),convb.cpu());compare(c,rc);
    gpu::add_inplace(x,c);ref::add_inplace(r,rc);compare(x,r);
    auto b=linearb.cuda();auto rb=linearb.cpu();auto l=gpu::linear(x,linearw.cuda(),&b);auto rl=ref::linear(r,linearw.cpu(),&rb);compare(l,rl);
    auto no_bias=gpu::linear(x,linearw.cuda());compare(no_bias,ref::linear(r,linearw.cpu()));
    gpu::gelu_inplace(l);ref::gelu_inplace(rl);compare(l,rl);
    gpu::softmax_rows_inplace(l);for(std::size_t i=0;i<n;++i)ref::softmax(rl.row(i),rl.cols());compare(l,rl);
    auto moved=std::move(l);compare(moved,rl);rejects([&]{gpu::gelu_inplace(l);});
    rejects([&]{gpu::add_inplace(x,moved);});rejects([&]{gpu::linear(x,convw.cuda());}); // width != d in these cases
    rejects([&]{gpu::embedding({-1},tw.cuda(),pw.cuda());});rejects([&]{gpu::embedding({19},tw.cuda(),pw.cuda());});
    rejects([&]{gpu::embedding({},tw.cuda(),pw.cuda());});rejects([&]{gpu::embedding({0},tw.cuda(),pw.cuda(),16);});
    rejects([&]{gpu::layer_norm(x,linearw.cuda(),normb.cuda());});
    gpu::synchronize();
}
}
int main(){try{
    rejects([]{gpu::Buffer x(0);});rejects([]{gpu::Matrix x(std::numeric_limits<std::size_t>::max(),2);});
    gpu::Buffer b(3);float v[]={1,-2,3},out[3]={};b.upload(v,3);rejects([&]{b.upload(v,2);});rejects([&]{b.download(out,2);});
    gpu::Buffer moved(1);moved=std::move(b);moved.download(out,3);require(std::equal(v,v+3,out),"buffer roundtrip");
    for(auto n:{1u,3u,9u})for(auto w:{1u,4u,12u})test_ops(n,257,w);
    ref::Matrix logits(3,5);for(std::size_t i=0;i<logits.size();++i)logits.data()[i]=10000.0f-static_cast<float>(i%5)*1000.0f;
    auto x=upload(logits);gpu::softmax_rows_inplace(x);for(std::size_t i=0;i<3;++i)ref::softmax(logits.row(i),5);compare(x,logits);
    ref::Matrix constant(2,1);constant.data()[0]=42;constant.data()[1]=-42;auto c=upload(constant);gpu::softmax_rows_inplace(c);constant.data()[0]=constant.data()[1]=1;compare(c,constant);
    gpu::synchronize();std::cout<<"PASS: buffer ownership, 9 shape/width cases, 7 GPU primitives, stable softmax, invalid inputs\n";return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
