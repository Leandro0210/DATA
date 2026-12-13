#include "data/cpu_cache.hpp"
#include "data/cuda_transformer_opt.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace data::inference;
namespace gpu = data::inference::cuda;
namespace cpu = data::inference::cpu;
namespace {
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void put32(std::string& s,std::size_t pos,std::uint32_t v){for(unsigned i=0;i<4;++i)s.at(pos+i)=static_cast<char>((v>>(8*i))&255);}
ModelWeights fixture(std::uint32_t width,std::uint32_t window){
    constexpr std::uint32_t v=7,d=4,l=2,h=2,c=6;
    const std::size_t count=v*d+c*d+l*(12*d*d+(16+width)*d)+2*d;
    std::string raw(36+4*count,'\0');raw.replace(0,4,"TLLM");const std::uint32_t fields[]={1,v,d,l,h,c,width,window};
    for(std::size_t i=0;i<8;++i)put32(raw,4+4*i,fields[i]);
    for(std::size_t i=0;i<count;++i){const float f=static_cast<float>(static_cast<int>((i*13+3)%31)-15)*.03125f;std::uint32_t bits;std::memcpy(&bits,&f,4);put32(raw,36+4*i,bits);}
    std::istringstream in(raw,std::ios::binary);return ModelWeights::read(in);
}
template<class F>void reject(F f){bool r=false;try{f();}catch(const std::exception&){r=true;}check(r,"expected rejection");}
void same(const gpu::Matrix& a,const cpu::Matrix& b){check(a.rows()==b.rows()&&a.cols()==b.cols(),"shape");const auto v=gpu::download_logits(a);for(std::size_t i=0;i<v.size();++i)check(std::abs(v[i]-b.data()[i])<=1e-5f,"logits mismatch");}
void run(std::uint32_t width,std::uint32_t window){
    const auto m=fixture(width,window);const gpu::DeviceWeights dm(m);gpu::opt::InferenceState a(dm),b(dm);
    same(gpu::opt::forward(dm,{1,2,3,4,5,6}),cpu::forward(m,{1,2,3,4,5,6}));
    same(gpu::opt::prefill(dm,{1,2,3}),cpu::prefill(m,{1,2,3}));
    const auto& c=m.config();check(a.cache_bytes()==c.kv_bytes(1)+4ULL*c.n_layers*c.d_model*(width-1),"cache bytes");
    reject([&]{a.decode_step(0);});reject([&]{a.prefill({});});
    std::vector<std::int32_t> x={1},y={2,3};same(a.prefill(x),cpu::prefill(m,x));same(b.prefill(y),cpu::prefill(m,y));
    reject([&]{a.decode_step(-1);});reject([&]{a.prefill({7});});check(a.position()==1,"invalid input modified state");
    for(int i=0;i<5;++i){x.push_back(i);same(a.decode_step(i),cpu::prefill(m,x));check(a.position()==x.size(),"position");if(y.size()<6){y.push_back(6-i);same(b.decode_step(6-i),cpu::prefill(m,y));}}
    reject([&]{a.decode_step(0);});check(a.position()==6,"overflow modified state");
    a.reset();check(a.position()==0,"reset");reject([&]{a.decode_step(0);});same(a.prefill({4,5}),cpu::prefill(m,{4,5}));same(a.decode_step(6),cpu::prefill(m,{4,5,6}));
    // All possible prefill/decode splits and boundary conditions.
    for(std::size_t split=1;split<=x.size();++split){std::vector<std::int32_t> p(x.begin(),x.begin()+split);same(a.prefill(p),cpu::prefill(m,p));for(std::size_t i=split;i<x.size();++i){p.push_back(x[i]);same(a.decode_step(x[i]),cpu::prefill(m,p));}}
    // Repeated same-shape prefill and decode reuse the exact device output allocation.
    a.prepare(3);const auto rebuilds=a.workspace_rebuilds();const auto bytes=a.workspace_bytes();
    const auto* p1=a.prefill({1,2,3}).data();const auto* p2=a.prefill({3,2,1}).data();
    check(p1==p2&&a.workspace_rebuilds()==rebuilds,"prompt workspace reuse");
    const auto* d1=a.decode_step(4).data();const auto* d2=a.decode_step(5).data();
    check(d1==d2&&a.workspace_bytes()==bytes&&a.workspace_rebuilds()==rebuilds,"decode workspace reuse");
    a.prepare(4);check(a.workspace_rebuilds()==rebuilds+1&&a.position()==5,"prepare does not reset cache");
    reject([&]{a.prepare(0);});reject([&]{a.prepare(7);});
    auto generated=gpu::opt::greedy_generate(a,{1,2},100);check(generated.size()==5&&a.position()==6,"greedy context cap");
    std::vector<std::int32_t> prefix={1,2};for(auto id:generated){const auto z=cpu::prefill(m,prefix);check(id==std::max_element(z.data(),z.data()+z.size())-z.data(),"greedy mismatch");if(prefix.size()<6)prefix.push_back(id);}
    check(gpu::opt::greedy_generate(a,{1},0).empty()&&a.position()==1,"zero generation");
}
}
int main(){try{for(auto width:{1U,4U,8U})for(auto window:{0U,1U,3U})run(width,window);std::cout<<"PASS: 9 width/window combinations, independent states, all splits, invalid input, reset, context, greedy, workspace reuse\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
