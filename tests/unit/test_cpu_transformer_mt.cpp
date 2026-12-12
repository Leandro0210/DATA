#include "data/cpu_cache.hpp"
#include "data/cpu_transformer_mt.hpp"
#include <future>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace data::inference;
using namespace data::inference::cpu;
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
void same(const Matrix& a,const Matrix& b){check(a.rows()==b.rows()&&a.cols()==b.cols(),"shape");for(std::size_t i=0;i<a.size();++i)check(std::isfinite(a.data()[i])&&std::abs(a.data()[i]-b.data()[i])<=1e-5f,"logits mismatch");}
void run(std::uint32_t width,std::uint32_t window,mt::ThreadPool& pool){
    const auto m=fixture(width,window);mt::InferenceState a(m,pool),b(m,pool);
    same(mt::forward(m,pool,{1,2,3}),cpu::forward(m,{1,2,3}));
    same(mt::prefill(m,pool,{1,2,3}),cpu::prefill(m,{1,2,3}));
    const auto& c=m.config();check(a.cache_bytes()==c.kv_bytes(1)+4ULL*c.n_layers*c.d_model*(width-1),"cache bytes");
    reject([&]{a.decode_step(0);});reject([&]{a.prefill({});});
    std::vector<std::int32_t> x={1},y={2,3};same(a.prefill(x),prefill(m,x));same(b.prefill(y),prefill(m,y));
    reject([&]{a.decode_step(-1);});reject([&]{a.prefill({7});});check(a.position()==1,"invalid input modified state");
    for(int i=0;i<5;++i){x.push_back(i);same(a.decode_step(i),prefill(m,x));check(a.position()==x.size(),"position");if(y.size()<6){y.push_back(6-i);same(b.decode_step(6-i),prefill(m,y));}}
    reject([&]{a.decode_step(0);});check(a.position()==6,"overflow modified state");
    a.reset();check(a.position()==0,"reset");reject([&]{a.decode_step(0);});same(a.prefill({4,5}),prefill(m,{4,5}));same(a.decode_step(6),prefill(m,{4,5,6}));
    // All possible prefill/decode splits and boundary conditions.
    for(std::size_t split=1;split<=x.size();++split){std::vector<std::int32_t> p(x.begin(),x.begin()+split);same(a.prefill(p),prefill(m,p));for(std::size_t i=split;i<x.size();++i){p.push_back(x[i]);same(a.decode_step(x[i]),prefill(m,p));}}
    auto generated=greedy_generate(a,{1,2},100);check(generated.size()==5&&a.position()==6,"greedy context cap");
    std::vector<std::int32_t> prefix={1,2};for(auto id:generated){const auto z=prefill(m,prefix);check(id==std::max_element(z.data(),z.data()+z.size())-z.data(),"greedy mismatch");if(prefix.size()<6)prefix.push_back(id);}
    check(greedy_generate(a,{1},0).empty()&&a.position()==1,"zero generation");
    // Concurrent callers own distinct states and share immutable model and pool.
    auto job=[&](int id){mt::InferenceState state(m,pool);return mt::greedy_generate(state,{id,2},5);};
    auto fa=std::async(std::launch::async,job,1);auto fb=std::async(std::launch::async,job,3);
    cpu::InferenceState baseline(m);check(fa.get()==cpu::greedy_generate(baseline,{1,2},5),"concurrent A");
    check(fb.get()==cpu::greedy_generate(baseline,{3,2},5),"concurrent B");
}
}
int main(){try{for(auto workers:{1U,2U,4U,8U,16U}){mt::ThreadPool pool(workers);for(auto width:{1U,4U,8U})for(auto window:{0U,1U,3U})run(width,window,pool); }std::cout<<"PASS: 45 worker/width/window combinations, concurrent states, all splits, invalid input, reset, context and greedy\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
