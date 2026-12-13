#include "data/cuda_transformer_opt.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define DATA_NVTX 1
#else
#define DATA_NVTX 0
#endif
namespace {
using namespace data::inference;
using Tokens=std::vector<std::int32_t>;
struct Range {
    explicit Range(const char* name) {
#if DATA_NVTX
        nvtxRangePushA(name);
#else
        (void)name; throw std::runtime_error("NVTX3 header unavailable at build time");
#endif
    }
    ~Range(){
#if DATA_NVTX
        nvtxRangePop();
#endif
    }
};
std::size_t number(const std::string& s,std::size_t max){
    if(s.empty() || s.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("expected unsigned integer");
    auto n=std::stoull(s);if(n>max)throw std::invalid_argument("out of range");return static_cast<std::size_t>(n);
}
void ready(const cuda::Matrix& m,std::vector<float>& host){m.download(host.data(),host.size());cuda::synchronize();}
void check(const std::vector<float>& host){if(!std::all_of(host.begin(),host.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("nonfinite logits");}
template<class State> void profile(State& state,const Tokens& prompt,const Tokens& decode,std::size_t vocab){
    std::vector<float> host(vocab);
    // Two warmups, outside named NVTX ranges. Both variants use the same host buffer.
    for(int i=0;i<2;++i){state.reset();ready(state.prefill(prompt),host);for(auto t:decode)ready(state.decode_step(t),host);check(host);}
    state.reset();cuda::synchronize();
    {Range r("prefill");ready(state.prefill(prompt),host);} check(host);
    {Range r("decode");for(auto t:decode)ready(state.decode_step(t),host);} check(host);
    if(state.position()!=prompt.size()+decode.size())throw std::runtime_error("profile position mismatch");
    std::cout<<"PASS: prefill="<<prompt.size()<<" decode="<<decode.size()<<" position="<<state.position()<<'\n';
}
}
int main(int argc,char** argv){try{
    if(argc<6)throw std::invalid_argument("usage: data_cuda_opt_profile WEIGHTS naive|opt PROMPT_N TOKEN...");
    const auto model=ModelWeights::load(argv[1]);const auto& cfg=model.config();
    const auto n=number(argv[3],cfg.context);const auto count=static_cast<std::size_t>(argc-4);
    if(!n||n>=count||count>static_cast<std::size_t>(cfg.context))throw std::invalid_argument("invalid prompt/decode size");
    Tokens ids;for(int i=4;i<argc;++i)ids.push_back(static_cast<std::int32_t>(number(argv[i],cfg.vocab_size-1)));
    Tokens prompt(ids.begin(),ids.begin()+n),decode(ids.begin()+n,ids.end());
    const cuda::DeviceWeights weights(model);
    if(std::string(argv[2])=="naive"){cuda::InferenceState state(weights);profile(state,prompt,decode,cfg.vocab_size);}
    else if(std::string(argv[2])=="opt"){cuda::opt::InferenceState state(weights);state.prepare(n);const auto before=state.workspace_rebuilds();profile(state,prompt,decode,cfg.vocab_size);if(before!=state.workspace_rebuilds())throw std::runtime_error("unexpected workspace rebuild");}
    else throw std::invalid_argument("unknown backend");
    return 0;
}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}
