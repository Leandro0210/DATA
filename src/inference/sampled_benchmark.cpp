#include "data/sampling.hpp"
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
namespace {
using namespace data::inference::sampling;
std::vector<double> uniforms(std::istream& in,S b){std::vector<double> u(b);for(auto& v:u)if(!(in>>v)||!std::isfinite(v)||v<0||v>=1)throw std::runtime_error("uniform input");return u;}
std::vector<int32_t> pick(const std::vector<std::vector<float>>& x,const std::vector<double>& u){if(x.size()!=u.size())throw std::runtime_error("batch shape");std::vector<int32_t> ids;for(S s=0;s<x.size();++s)ids.push_back(sample_at(distribution(x[s].data(),x[s].size(),Options{1.0,0,.9}),u[s]));return ids;}
void print_ids(const std::vector<int32_t>& x){for(S i=0;i<x.size();++i){if(i)std::cout<<'|';std::cout<<x[i];}}
void row(S r,S warm,S pos,long long ns,S cache,const std::vector<int32_t>& in,const std::vector<int32_t>& out){if(ns<=0)throw std::runtime_error("timer");std::cout<<r<<','<<int(r<warm)<<','<<pos<<','<<ns<<','<<cache<<',';print_ids(in);std::cout<<',';print_ids(out);std::cout<<'\n';}
void dump(std::ostream& f,const std::vector<std::vector<float>>& x,S v){for(auto& a:x)capture(f,a,v);}
}
int main(int argc,char**argv){try{
static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"FP32");if(argc<2)throw std::invalid_argument("sample or decode");std::string mode=argv[1];
std::cout<<"round,warmup,context,elapsed_ns,cache_bytes,input_ids,sampled_ids\n";
if(mode=="sample"){
 if(argc!=7)throw std::invalid_argument("sample BATCH WARM RUNS INPUT CAPTURE");S b=num(argv[2],64),warm=num(argv[3],20),runs=num(argv[4],100);if(!b||!warm||!runs)throw std::invalid_argument("shape");std::ifstream in(argv[5]);std::ofstream f(argv[6],std::ios::binary);if(!in||!f)throw std::runtime_error("file open");
 for(S r=0;r<warm+runs;++r){std::vector<std::vector<float>> x(b,std::vector<float>(1024));for(auto& a:x)for(float& v:a)if(!(in>>v)||!std::isfinite(v))throw std::runtime_error("logit input");auto u=uniforms(in,b);auto start=Clock::now();auto out=pick(x,u);auto ns=elapsed(start,Clock::now());dump(f,x,1024);row(r,warm,0,ns,0,{},out);}
 std::string extra;if(in>>extra)throw std::runtime_error("extra input");f.close();if(!f)throw std::runtime_error("capture close");return 0;
}
if(mode!="decode"||argc!=11)throw std::invalid_argument("decode WEIGHTS BACKEND BATCH TARGET WARM RUNS POLICY INPUT CAPTURE");
std::string label=argv[3],policy=argv[8];bool exact=policy=="exact";if(!exact&&policy!="trajectory")throw std::invalid_argument("policy");S b=num(argv[4],16),target=num(argv[5],4096),warm=num(argv[6],20),runs=num(argv[7],100);if(!b||!warm||!runs||target<=(exact?1:warm+runs))throw std::invalid_argument("shape");S n=target-(exact?1:warm+runs);data::Config cfg;{auto m=ModelWeights::load(argv[2]);cfg=m.config();}if(target>S(cfg.context))throw std::invalid_argument("context");
std::ifstream in(argv[9]);std::ofstream f(argv[10],std::ios::binary);if(!in||!f)throw std::runtime_error("file open");std::vector<IDs> prompts(b,IDs(n));for(auto& p:prompts)for(auto& t:p){long long v;if(!(in>>v)||v<0||v>=cfg.vocab_size)throw std::runtime_error("prompt token");t=int32_t(v);}
std::unique_ptr<Runner> engine;if(label=="CPU-MT2"&&b==1)engine=std::make_unique<MT>(argv[2]);
#ifdef DATA_SCALE_CUDA
else if(label=="CUDA-naive"&&b==1)engine=std::make_unique<Naive>(argv[2]);
#endif
else engine=std::make_unique<BatchRunner>(argv[2],label,b);
std::vector<int32_t> next;
for(S r=0;r<warm+runs;++r){if(exact||r==0){engine->reset();std::vector<std::vector<float>> first;for(S s=0;s<b;++s)first.push_back(engine->prefill(s,prompts[s]));next=pick(first,uniforms(in,b));dump(f,first,cfg.vocab_size);}auto u=uniforms(in,b);std::vector<DecodeItem> items;for(S s=0;s<b;++s)items.push_back({s,next[s]});auto start=Clock::now();auto logits=engine->decode(items);auto out=pick(logits,u);auto ns=elapsed(start,Clock::now());dump(f,logits,cfg.vocab_size);row(r,warm,exact?target:n+r+1,ns,engine->bytes(),next,out);next=std::move(out);}
std::string extra;if(in>>extra)throw std::runtime_error("extra input");f.close();if(!f)throw std::runtime_error("capture close");return 0;
}catch(const std::exception&e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}
