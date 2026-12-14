#include "data/inference_engine.hpp"
#include "data/cpu_cache.hpp"
#include "data/cpu_transformer_mt.hpp"
#ifdef DATA_SERVER_CUDA
#include "data/cuda_transformer_opt.hpp"
#endif
#include <stdexcept>
#include <utility>
namespace data::server {
namespace {
using namespace inference;
using namespace inference::generation;
std::vector<float> host(const cpu::Matrix& m){
    if(m.rows()!=1)throw std::runtime_error("invalid logits shape");
    return {m.data(),m.data()+m.size()};
}
#ifdef DATA_SERVER_CUDA
std::vector<float> host(const cuda::Matrix& m){
    if(m.rows()!=1)throw std::runtime_error("invalid logits shape");
    return cuda::download_logits(m);
}
#endif
class RealEngine final : public Engine {
public:
    explicit RealEngine(const EngineConfig& c):kind_(c.backend),model_(ModelWeights::load(c.weights)),merges_(bpe::load_merges(c.merges.string())){
        bpe::validate_merges(merges_);
        if(bpe::base_vocab+merges_.size()!=static_cast<std::size_t>(model_.config().vocab_size))throw std::invalid_argument("tokenizer/model vocabulary mismatch");
        if(kind_=="cpu-mt")pool_=std::make_unique<mt::ThreadPool>(c.workers);
#ifdef DATA_SERVER_CUDA
        if(kind_=="cuda-naive"||kind_=="cuda-opt")device_=std::make_unique<cuda::DeviceWeights>(model_);
#endif
    }
    Result run(const Request& r) override {
        if(r.options.capture_logits)throw std::invalid_argument("server logits capture unsupported");
        if(kind_=="cpu-seq"){cpu::InferenceState s(model_);return generate_with(s,r);}
        if(kind_=="cpu-mt"){mt::InferenceState s(model_,*pool_);return generate_with(s,r);}
#ifdef DATA_SERVER_CUDA
        if(kind_=="cuda-naive"){cuda::InferenceState s(*device_);return generate_with(s,r);}
        if(kind_=="cuda-opt"){cuda::opt::InferenceState s(*device_);return generate_with(s,r);}
#endif
        throw std::logic_error("unsupported engine");
    }
private:
    template<class State> Result generate_with(State& s,const Request& r){
        Backend b{s.capacity(),static_cast<std::size_t>(model_.config().vocab_size),[&](const IDs& ids){return host(s.prefill(ids));},[&](std::int32_t t){return host(s.decode_step(t));},[&]{return s.position();}};
        return generate(r.prompt,merges_,b,r.options);
    }
    std::string kind_;
    ModelWeights model_;
    std::vector<bpe::Merge> merges_;
    std::unique_ptr<mt::ThreadPool> pool_;
#ifdef DATA_SERVER_CUDA
    std::unique_ptr<cuda::DeviceWeights> device_;
#endif
};
}
EngineFactory inference_factory(EngineConfig c){
    if(c.workers<1||c.workers>256)throw std::invalid_argument("workers outside 1..256");
    if(c.backend!="cpu-seq"&&c.backend!="cpu-mt"&&c.backend!="cuda-naive"&&c.backend!="cuda-opt")throw std::invalid_argument("unknown backend");
#ifndef DATA_SERVER_CUDA
    if(c.backend=="cuda-naive"||c.backend=="cuda-opt")throw std::invalid_argument("CUDA backend unavailable");
#endif
    return [c=std::move(c)]{return std::make_unique<RealEngine>(c);};
}
}
