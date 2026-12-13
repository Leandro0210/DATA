#include "data/cpu_cache.hpp"
#include "data/cpu_transformer_mt.hpp"
#include "data/cuda_transformer_opt.hpp"
#include <fstream>
#include <iomanip>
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
// Return identical host-ready output types. GPU D2H copy and completion are timed.
cpu::Matrix host(cpu::Matrix x) { return x; }
cpu::Matrix host(cuda::Matrix x) {
    cpu::Matrix y(x.rows(),x.cols()); x.download(y.data(),y.size());
    cuda::synchronize(); return y;
}
cpu::Matrix host_opt(const cuda::Matrix& x) {
    cpu::Matrix y(x.rows(),x.cols()); x.download(y.data(),y.size()); cuda::synchronize(); return y;
}
template<class State> cpu::Matrix prefill_host(State& state,const Tokens& ids){return host(state.prefill(ids));}
template<class State> cpu::Matrix decode_host(State& state,std::int32_t id){return host(state.decode_step(id));}
cpu::Matrix prefill_host(cuda::opt::InferenceState& state,const Tokens& ids){return host_opt(state.prefill(ids));}
cpu::Matrix decode_host(cuda::opt::InferenceState& state,std::int32_t id){return host_opt(state.decode_step(id));}
template<class State> Timed measure(State& state,const Tokens& prompt,const Tokens& decode) {
    state.reset(); Outputs out; out.reserve(decode.size()+1);
    const auto a=Clock::now(); auto first=prefill_host(state,prompt); const auto b=Clock::now();
    out.push_back(std::move(first));
    const auto c=Clock::now();
    for(auto t:decode) out.push_back(decode_host(state,t));
    const auto d=Clock::now();
    return {std::move(out),ns(a,b),ns(c,d),state.position(),state.cache_bytes()};
}
// Validate every output outside the timer. FNV digest is a repeat diagnostic,
// not a substitute for the direct comparison below.
struct Metrics { std::uint64_t hash=14695981039346656037ull; double max_abs=0, max_fraction=0; };
Metrics verify(const Timed& x,const Timed& baseline,std::size_t vocab,std::size_t n,std::size_t steps,std::size_t bytes,bool gpu) {
    if(x.position!=n+steps || x.bytes!=bytes || x.outputs.size()!=steps+1 || baseline.outputs.size()!=steps+1 || x.prefill_ns<=0 || x.decode_ns<=0) throw std::runtime_error("invalid benchmark state/time");
    Metrics m;
    for(std::size_t i=0;i<x.outputs.size();++i){const auto& a=x.outputs[i];const auto& b=baseline.outputs[i];
        if(a.rows()!=1 || a.cols()!=vocab || b.rows()!=1 || b.cols()!=vocab) throw std::runtime_error("invalid logits shape");
        if(!gpu && std::memcmp(a.data(),b.data(),a.size()*sizeof(float))!=0) throw std::runtime_error("CPU logits differ from seq");
        for(std::size_t j=0;j<a.size();++j){
            if(!std::isfinite(a.data()[j]) || !std::isfinite(b.data()[j])) throw std::runtime_error("nonfinite logits");
            const double error=std::abs(double(a.data()[j])-double(b.data()[j]));
            const double fraction=error/(0.001+0.0001*std::abs(double(b.data()[j])));
            if(fraction>1) throw std::runtime_error("logit tolerance exceeded");
            m.max_abs=std::max(m.max_abs,error);m.max_fraction=std::max(m.max_fraction,fraction);
            std::uint32_t bits;std::memcpy(&bits,a.data()+j,4);for(unsigned k=0;k<4;++k){m.hash^=(bits>>(8*k))&255u;m.hash*=1099511628211ull;}
        }
        if(std::max_element(a.data(),a.data()+a.size())-a.data()!=std::max_element(b.data(),b.data()+b.size())-b.data()) throw std::runtime_error("argmax mismatch");
    }
    return m;
}
// One full host-ready trace per backend and length (round zero). Canonical LE FP32.
void capture(std::ostream& out,const Timed& x){
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"requires IEEE FP32");
    for(const auto& a:x.outputs)for(std::size_t j=0;j<a.size();++j){std::uint32_t bits;std::memcpy(&bits,a.data()+j,4);for(unsigned k=0;k<4;++k)out.put(static_cast<char>((bits>>(8*k))&255u));}
    if(!out)throw std::runtime_error("capture write failed");
}
}
int main(int argc,char** argv){try{
    if(argc<8)throw std::invalid_argument("usage: data_cuda_opt_benchmark WEIGHTS RUNS WARMUP DECODE LENGTHS_CSV CAPTURE TOKEN...");
    const auto model=ModelWeights::load(argv[1]);const auto& cfg=model.config();
    const auto reps=number(argv[2],100),warm=number(argv[3],20),steps=number(argv[4],cfg.context);const auto lens=lengths(argv[5],cfg.context);
    if(!reps || !warm || !steps || lens.back()+steps>static_cast<std::size_t>(cfg.context) || static_cast<std::size_t>(argc-7)!=lens.back()+steps)throw std::invalid_argument("invalid experiment size");
    Tokens ids;for(int i=7;i<argc;++i)ids.push_back(static_cast<std::int32_t>(number(argv[i],cfg.vocab_size-1)));
    cpu::InferenceState seq(model);mt::ThreadPool p1(1),p2(2);mt::InferenceState mt1(model,p1),mt2(model,p2);
    const cuda::DeviceWeights device(model);cuda::InferenceState gpu(device);cuda::opt::InferenceState opt(device);cuda::synchronize();
    const auto bytes=seq.cache_bytes();
    std::ofstream captures(argv[6],std::ios::binary|std::ios::trunc);if(!captures)throw std::runtime_error("capture open failed");
    std::cout<<"prompt,backend,round,warmup,prefill_ns,decode_ns,position,cache_bytes,logits_verified,output_fnv64,max_abs,max_tolerance_fraction\n"<<std::setprecision(17);
    for(auto n:lens){
        const Tokens prompt(ids.begin(),ids.begin()+n),decode(ids.begin()+n,ids.begin()+n+steps);
        opt.prepare(n); cuda::synchronize();
        const auto prepared_rebuilds=opt.workspace_rebuilds();
        const auto prepared_bytes=opt.workspace_bytes();
        const auto baseline=measure(seq,prompt,decode); // untallied reference
        std::uint64_t hashes[5]{};
        for(std::size_t round=0;round<warm+reps;++round){
            for(std::size_t order=0;order<5;++order){
                const auto backend=(order+round)%5;
                const auto x=backend==0?measure(seq,prompt,decode):backend==1?measure(mt1,prompt,decode):backend==2?measure(mt2,prompt,decode):backend==3?measure(gpu,prompt,decode):measure(opt,prompt,decode);
                if(opt.workspace_rebuilds()!=prepared_rebuilds || opt.workspace_bytes()!=prepared_bytes)throw std::runtime_error("unexpected workspace rebuild");
                const auto m=verify(x,baseline,cfg.vocab_size,n,steps,bytes,backend>=3);
                if(round==0){hashes[backend]=m.hash;capture(captures,x);}else if(hashes[backend]!=m.hash)throw std::runtime_error("repeat digest mismatch");
                std::cout<<n<<','<<backend<<','<<round<<','<<(round<warm?1:0)<<','<<x.prefill_ns<<','<<x.decode_ns<<','<<x.position<<','<<x.bytes<<','<<(steps+1)*cfg.vocab_size<<','<<m.hash<<','<<m.max_abs<<','<<m.max_fraction<<'\n';
            }
        }
        std::cerr<<"PASS: N="<<n<<" all five backends, "<<warm+reps<<" rounds; opt workspace bytes="<<prepared_bytes<<", rebuilds="<<prepared_rebuilds<<" (unchanged during rounds)\n";
    }
    captures.close();if(!captures)throw std::runtime_error("capture close failed");return 0;
}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}
