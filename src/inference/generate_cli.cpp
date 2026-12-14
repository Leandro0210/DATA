#include "data/generation.hpp"
#include "data/cpu_cache.hpp"
#include "data/cpu_transformer_mt.hpp"
#ifdef DATA_GENERATE_CUDA
#include "data/cuda_transformer_opt.hpp"
#endif
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <stdexcept>
namespace {
using namespace data::inference;
using namespace data::inference::generation;
std::uint64_t integer(const std::string& s){
    if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("invalid unsigned integer");
    return std::stoull(s);
}
std::size_t size(const std::string& s){const auto n=integer(s);if(n>std::numeric_limits<std::size_t>::max())throw std::invalid_argument("size overflow");return static_cast<std::size_t>(n);}
double real(const std::string& s){std::size_t p=0;auto n=std::stod(s,&p);if(p!=s.size())throw std::invalid_argument("invalid number");return n;}
std::string hex(const std::string& s){const char* digits="0123456789abcdef";std::string r;for(unsigned char c:s){r+=digits[c>>4];r+=digits[c&15];}return r;}
std::string unhex(const std::string& s){if(s.size()%2||s.size()>2*1024*1024)throw std::invalid_argument("invalid hex length");auto nib=[](char c){if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;if(c>='A'&&c<='F')return c-'A'+10;throw std::invalid_argument("invalid hex digit");};std::string r;for(std::size_t i=0;i<s.size();i+=2)r+=static_cast<char>(16*nib(s[i])+nib(s[i+1]));return r;}
std::string read_prompt(const std::string& path){std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open prompt file");std::string s;char c;while(f.get(c)){if(s.size()==1024*1024)throw std::invalid_argument("prompt too large");s+=c;}if(f.bad())throw std::runtime_error("prompt read failed");return s;}
std::vector<float> host(const cpu::Matrix& m){if(m.rows()!=1)throw std::runtime_error("invalid logits");return {m.data(),m.data()+m.size()};}
#ifdef DATA_GENERATE_CUDA
std::vector<float> host(const cuda::Matrix& m){if(m.rows()!=1)throw std::runtime_error("invalid logits");return cuda::download_logits(m);}
#endif
template<class State> Result run(State& state,const ModelWeights& model,const std::string& prompt,const std::vector<data::bpe::Merge>& merges,Options options){
    Backend b{state.capacity(),static_cast<std::size_t>(model.config().vocab_size),[&](const IDs& ids){return host(state.prefill(ids));},[&](std::int32_t t){return host(state.decode_step(t));},[&](){return state.position();}};
    return generate(prompt,merges,b,options);
}
template<class T> void array(const std::vector<T>& xs){std::cout<<'[';bool first=true;for(auto x:xs){if(!first)std::cout<<',';first=false;std::cout<<x;}std::cout<<']';}
}
int main(int argc,char** argv){try{
    using namespace data::inference;
    const std::map<std::string,std::string> defaults={{"--backend","cpu-seq"},{"--max-new-tokens","32"},{"--temperature","0"},{"--top-k","0"},{"--top-p","1"},{"--seed","1337"},{"--workers","2"},{"--trace","0"}};
    std::map<std::string,std::string> a;
    for(int i=1;i<argc;i+=2){std::string key=argv[i];if(i+1==argc||(!defaults.count(key)&&key!="--weights"&&key!="--merges"&&key!="--prompt"&&key!="--prompt-hex"&&key!="--prompt-file")||!a.emplace(key,argv[i+1]).second)throw std::invalid_argument("unknown, duplicate or incomplete option");}
    for(const auto& x:defaults)a.emplace(x);
    if(!a.count("--weights")||!a.count("--merges")||a.count("--prompt")+a.count("--prompt-hex")+a.count("--prompt-file")!=1)throw std::invalid_argument("provide --weights --merges and exactly one prompt option");
    const auto backend=a.at("--backend");
    if(backend!="cpu-seq"&&backend!="cpu-mt"&&backend!="cuda-naive"&&backend!="cuda-opt")throw std::invalid_argument("unknown backend");
#ifndef DATA_GENERATE_CUDA
    if(backend=="cuda-naive"||backend=="cuda-opt")throw std::invalid_argument("CUDA backend unavailable in CPU-only build");
#endif
    const auto workers=size(a.at("--workers"));if(workers==0||workers>256)throw std::invalid_argument("workers outside 1..256");
    const auto trace=size(a.at("--trace"));if(trace>1)throw std::invalid_argument("trace must be 0 or 1");
    Options o{size(a.at("--max-new-tokens")),{real(a.at("--temperature")),size(a.at("--top-k")),real(a.at("--top-p"))},integer(a.at("--seed")),trace==1};
    const auto prompt=a.count("--prompt")?a.at("--prompt"):a.count("--prompt-hex")?unhex(a.at("--prompt-hex")):read_prompt(a.at("--prompt-file"));
    const auto model=ModelWeights::load(a.at("--weights"));const auto merges=data::bpe::load_merges(a.at("--merges"));
    Result r;std::size_t cache=0,workspace=0;
    if(backend=="cpu-seq"){cpu::InferenceState s(model);r=run(s,model,prompt,merges,o);cache=s.cache_bytes();}
    else if(backend=="cpu-mt"){mt::ThreadPool pool(workers);mt::InferenceState s(model,pool);r=run(s,model,prompt,merges,o);cache=s.cache_bytes();}
#ifdef DATA_GENERATE_CUDA
    else {cuda::DeviceWeights m(model);if(backend=="cuda-naive"){cuda::InferenceState s(m);r=run(s,model,prompt,merges,o);cache=s.cache_bytes();}else{cuda::opt::InferenceState s(m);r=run(s,model,prompt,merges,o);cache=s.cache_bytes();workspace=s.workspace_bytes();}}
#endif
    std::cout.imbue(std::locale::classic());std::cout<<std::setprecision(std::numeric_limits<float>::max_digits10);
    std::cout<<"{\"backend\":\""<<backend<<"\",\"prompt_hex\":\""<<hex(prompt)<<"\",\"prompt_ids\":";array(r.prompt_ids);std::cout<<",\"generated_ids\":";array(r.generated_ids);
    std::cout<<",\"continuation_hex\":\""<<hex(r.continuation)<<"\",\"position\":"<<r.position<<",\"stop_reason\":\""<<r.stop_reason<<"\",\"cache_bytes\":"<<cache<<",\"workspace_bytes\":"<<workspace<<",\"logits\":[";
    for(std::size_t i=0;i<r.logits.size();++i){if(i)std::cout<<',';array(r.logits[i]);}std::cout<<"]}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
