#include "data/batch_backend.hpp"
#include "data/cpu_cache.hpp"
#include "data/cpu_transformer_mt.hpp"
#ifdef DATA_SCALE_CUDA
#include "data/cuda_transformer_opt.hpp"
#include "data/cuda_batch.hpp"
namespace data::inference::cuda::opt {
std::unique_ptr<server::BatchBackend> make_cuda_batch_scaled(const DeviceWeights&,std::size_t);
}
#endif
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace data::inference;
using namespace data::server;
using Clock=std::chrono::steady_clock;
using IDs=generation::IDs;
using S=std::size_t;
namespace {
S num(const char* s,S limit){std::string t(s);if(t.empty()||t.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("integer");auto n=std::stoull(t);if(n>limit)throw std::invalid_argument("range");return S(n);}
long long elapsed(Clock::time_point a,Clock::time_point b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();}
void capture(std::ostream& f,const std::vector<float>& x,S v){if(x.size()!=v)throw std::runtime_error("logit shape");for(float y:x){if(!std::isfinite(y))throw std::runtime_error("nonfinite logits");std::uint32_t bits;std::memcpy(&bits,&y,4);for(unsigned k=0;k<4;++k)f.put(char((bits>>(8*k))&255));}if(!f)throw std::runtime_error("capture write");}
std::vector<float> host(cpu::Matrix m){return {m.data(),m.data()+m.size()};}
#ifdef DATA_SCALE_CUDA
std::vector<float> host(cuda::Matrix m){std::vector<float>x(m.size());m.download(x.data(),x.size());cuda::synchronize();return x;}
#endif
struct Runner{virtual ~Runner()=default;virtual S bytes()const=0;virtual void reset()=0;virtual std::vector<float> prefill(S,const IDs&)=0;virtual std::vector<std::vector<float>> decode(const std::vector<DecodeItem>&)=0;};
struct BatchRunner:Runner{std::unique_ptr<BatchBackend> impl;S b;
#ifdef DATA_SCALE_CUDA
 std::unique_ptr<cuda::DeviceWeights> device;
#endif
 BatchRunner(const std::filesystem::path&p,const std::string& label,S batch):b(batch){
#ifdef DATA_SCALE_CUDA
 if(label=="CUDA-batch"){device=std::make_unique<cuda::DeviceWeights>(ModelWeights::load(p));impl=cuda::opt::make_cuda_batch_scaled(*device,b);return;}
#endif
 if(label!="CPU-seq")throw std::invalid_argument("backend");impl=make_batch_backend(p,"cpu-seq",b);}
 ~BatchRunner(){impl.reset();} S bytes()const override{return impl->cache_bytes();}void reset()override{for(S s=0;s<b;++s)impl->reset(s);}std::vector<float> prefill(S s,const IDs& ids)override{return impl->prefill(s,ids);}std::vector<std::vector<float>> decode(const std::vector<DecodeItem>& items)override{return impl->decode(items);}};
struct MT:Runner{ModelWeights m;mt::ThreadPool pool{2};mt::InferenceState state;MT(const char*p):m(ModelWeights::load(p)),state(m,pool){}S bytes()const override{return state.cache_bytes();}void reset()override{state.reset();}std::vector<float> prefill(S,const IDs& ids)override{return host(state.prefill(ids));}std::vector<std::vector<float>> decode(const std::vector<DecodeItem>& i)override{return {host(state.decode_step(i.at(0).token))};}};
#ifdef DATA_SCALE_CUDA
struct Naive:Runner{cuda::DeviceWeights m;cuda::InferenceState state;Naive(const char*p):m(ModelWeights::load(p)),state(m){}S bytes()const override{return state.cache_bytes();}void reset()override{state.reset();}std::vector<float> prefill(S,const IDs& ids)override{return host(state.prefill(ids));}std::vector<std::vector<float>> decode(const std::vector<DecodeItem>& i)override{return {host(state.decode_step(i.at(0).token))};}};
#endif
}
int main(int argc,char**argv){try{static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"FP32");if(argc!=10)throw std::invalid_argument("WEIGHTS BACKEND PHASE BATCH PROMPT WARM RUNS IDS_FILE CAPTURE");std::string label=argv[2],phase=argv[3];const bool dec=phase=="decode";if(!dec&&phase!="prefill")throw std::invalid_argument("phase");S b=num(argv[4],16),n=num(argv[5],4096),warm=num(argv[6],20),runs=num(argv[7],100);if(!b||!n||!warm||!runs||(!dec&&b!=1))throw std::invalid_argument("shape");data::Config cfg;{auto m=ModelWeights::load(argv[1]);cfg=m.config();}S steps=dec?warm+runs:0;if(n+steps>S(cfg.context))throw std::invalid_argument("context");std::ifstream ids(argv[8]);std::vector<IDs> prompts(b),tokens(b);for(S s=0;s<b;++s)for(S j=0;j<n+steps;++j){long long t;if(!(ids>>t)||t<0||t>=cfg.vocab_size)throw std::runtime_error("input tokens");(j<n?prompts[s]:tokens[s]).push_back(std::int32_t(t));}std::string extra;if(ids>>extra)throw std::runtime_error("extra tokens");std::unique_ptr<Runner> engine;if(label=="CPU-MT2"&&b==1)engine=std::make_unique<MT>(argv[1]);
#ifdef DATA_SCALE_CUDA
 else if(label=="CUDA-naive"&&b==1)engine=std::make_unique<Naive>(argv[1]);
#endif
 else engine=std::make_unique<BatchRunner>(argv[1],label,b);
std::ofstream f(argv[9],std::ios::binary|std::ios::trunc);if(!f)throw std::runtime_error("capture open");std::cout<<"round,warmup,position,elapsed_ns,cache_bytes\n";if(dec){auto a=Clock::now();for(S s=0;s<b;++s)capture(f,engine->prefill(s,prompts[s]),cfg.vocab_size);std::cerr<<"INITIAL_PREFILL_NS="<<elapsed(a,Clock::now())<<'\n';}
for(S r=0;r<warm+runs;++r){long long ns;if(dec){std::vector<DecodeItem> items;for(S s=0;s<b;++s)items.push_back({s,tokens[s][r]});auto a=Clock::now();auto x=engine->decode(items);ns=elapsed(a,Clock::now());if(x.size()!=b)throw std::runtime_error("batch rows");for(auto& v:x)capture(f,v,cfg.vocab_size);}else{engine->reset();auto a=Clock::now();auto x=engine->prefill(0,prompts[0]);ns=elapsed(a,Clock::now());capture(f,x,cfg.vocab_size);}if(ns<=0)throw std::runtime_error("timer");std::cout<<r<<','<<(r<warm?1:0)<<','<<(dec?n+r+1:n)<<','<<ns<<','<<engine->bytes()<<'\n';}f.close();if(!f)throw std::runtime_error("capture close");return 0;}catch(const std::exception&e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}
