#include "data/cpu_cache.hpp"
#include "data/cpu_transformer_mt.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace data::inference;
using Clock=std::chrono::steady_clock;
using Tokens=std::vector<std::int32_t>;
using Outputs=std::vector<cpu::Matrix>;
struct Timed { Outputs outputs; long long prefill_ns, decode_ns; std::size_t position, bytes; };
std::size_t number(const std::string& s, std::size_t limit) {
    if(s.empty() || s.find_first_not_of("0123456789")!=std::string::npos) throw std::invalid_argument("expected unsigned integer");
    auto n=std::stoull(s); if(n>limit) throw std::invalid_argument("integer out of range"); return static_cast<std::size_t>(n);
}
std::vector<std::size_t> lengths(const std::string& s,std::size_t limit) {
    std::vector<std::size_t> out; std::istringstream input(s); std::string part;
    if(s.empty() || s.back()==',') throw std::invalid_argument("empty lengths");
    while(std::getline(input,part,',')) {auto n=number(part,limit); if(!n || (!out.empty() && n<=out.back())) throw std::invalid_argument("lengths must be positive and ascending");out.push_back(n);}
    return out;
}
long long ns(Clock::time_point a,Clock::time_point b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();}
template<class State> Timed measure(State& state,const Tokens& prompt,const Tokens& decode) {
    state.reset(); Outputs out; out.reserve(decode.size()+1);
    const auto a=Clock::now(); auto first=state.prefill(prompt); const auto b=Clock::now();
    out.push_back(std::move(first));
    const auto c=Clock::now();
    for(auto t:decode) out.push_back(state.decode_step(t));
    const auto d=Clock::now();
    return {std::move(out),ns(a,b),ns(c,d),state.position(),state.cache_bytes()};
}
// Verify outside the timing regions. FNV-1a over canonical little-endian float bits
// is diagnostic only; the actual check is a direct byte-for-byte comparison.
std::uint64_t verify(const Timed& x,const Timed& baseline,std::size_t vocab,std::size_t n,std::size_t steps,std::size_t bytes) {
    if(x.position!=n+steps || x.bytes!=bytes || x.outputs.size()!=steps+1 || baseline.outputs.size()!=steps+1 || x.prefill_ns<=0 || x.decode_ns<=0) throw std::runtime_error("invalid benchmark state/time");
    std::uint64_t hash=14695981039346656037ull;
    for(std::size_t i=0;i<x.outputs.size();++i){const auto& a=x.outputs[i];const auto& b=baseline.outputs[i];
        if(a.rows()!=1 || a.cols()!=vocab || b.size()!=a.size() || std::memcmp(a.data(),b.data(),a.size()*sizeof(float))!=0) throw std::runtime_error("logits differ from sequential baseline");
        for(std::size_t j=0;j<a.size();++j){if(!std::isfinite(a.data()[j])) throw std::runtime_error("nonfinite logits");std::uint32_t bits;std::memcpy(&bits,a.data()+j,4);for(unsigned k=0;k<4;++k){hash^=(bits>>(8*k))&255u;hash*=1099511628211ull;}}
    }
    return hash;
}
}
int main(int argc,char** argv){try{
    if(argc<7) throw std::invalid_argument("usage: data_cpu_benchmark WEIGHTS RUNS WARMUP DECODE LENGTHS_CSV TOKEN...");
    const auto model=ModelWeights::load(argv[1]);const auto& cfg=model.config();
    const auto reps=number(argv[2],100), warm=number(argv[3],20), steps=number(argv[4],cfg.context);const auto lens=lengths(argv[5],cfg.context);
    if(!reps || !warm || !steps || lens.back()+steps>static_cast<std::size_t>(cfg.context) || static_cast<std::size_t>(argc-6)!=lens.back()+steps) throw std::invalid_argument("invalid experiment size");
    Tokens ids;for(int i=6;i<argc;++i) ids.push_back(static_cast<std::int32_t>(number(argv[i],cfg.vocab_size-1)));
    const std::vector<std::size_t> counts{1,2,4,8,16};
    cpu::InferenceState seq(model);
    std::vector<std::unique_ptr<mt::ThreadPool>> pools;
    std::vector<std::unique_ptr<mt::InferenceState>> states;
    for(auto count:counts){pools.push_back(std::make_unique<mt::ThreadPool>(count));states.push_back(std::make_unique<mt::InferenceState>(model,*pools.back()));}
    const auto bytes=seq.cache_bytes();
    std::cout<<"prompt,workers,round,warmup,prefill_ns,decode_ns,position,cache_bytes,logits_verified,output_fnv64\n";
    for(auto n:lens){
        const Tokens prompt(ids.begin(),ids.begin()+n), decode(ids.begin()+n,ids.begin()+n+steps);
        const auto baseline=measure(seq,prompt,decode); // untallied reference
        for(std::size_t round=0;round<warm+reps;++round){
            for(std::size_t order=0;order<=counts.size();++order){
                const auto backend=(order+round)%(counts.size()+1);
                const auto x=backend==0?measure(seq,prompt,decode):measure(*states[backend-1],prompt,decode);
                const auto hash=verify(x,baseline,cfg.vocab_size,n,steps,bytes);
                std::cout<<n<<','<<(backend?counts[backend-1]:0)<<','<<round<<','<<(round<warm?1:0)<<','<<x.prefill_ns<<','<<x.decode_ns<<','<<x.position<<','<<x.bytes<<','<<(steps+1)*cfg.vocab_size<<','<<hash<<'\n';
            }
        }
        std::cerr<<"PASS: N="<<n<<" all six backends, "<<warm+reps<<" rounds\n";
    }
    return 0;
}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}
