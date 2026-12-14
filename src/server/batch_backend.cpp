#include "data/batch_backend.hpp"
#include "data/cpu_cache.hpp"
#ifdef DATA_BATCH_CUDA
#include "data/cuda_batch.hpp"
#endif
#include <stdexcept>
namespace data::server {
namespace {
using namespace inference;
class CPU final:public BatchBackend {
    ModelWeights model_;std::vector<std::unique_ptr<cpu::InferenceState>> slots_;
    static std::vector<float> host(const cpu::Matrix& m){return {m.data(),m.data()+m.size()};}
public:
    CPU(const std::filesystem::path& p,std::size_t slots):model_(ModelWeights::load(p)),slots_(slots){for(auto& s:slots_)s=std::make_unique<cpu::InferenceState>(model_);}
    std::size_t context()const noexcept override{return model_.config().context;}
    std::size_t vocab()const noexcept override{return model_.config().vocab_size;}
    std::size_t cache_bytes()const noexcept override{return slots_.size()*slots_[0]->cache_bytes();}
    std::vector<float> prefill(std::size_t s,const generation::IDs& ids)override{if(slots_.at(s)->position())throw std::logic_error("occupied slot");return host(slots_[s]->prefill(ids));}
    std::vector<std::vector<float>> decode(const std::vector<DecodeItem>& items)override{
        if(items.empty()||items.size()>slots_.size())throw std::invalid_argument("batch size");std::vector<bool> seen(slots_.size());for(auto i:items){if(i.slot>=slots_.size()||seen[i.slot]||!slots_[i.slot]->position()||slots_[i.slot]->position()>=context()||i.token<0||std::size_t(i.token)>=vocab())throw std::invalid_argument("decode slot/token");seen[i.slot]=true;}
        std::vector<std::vector<float>> out;for(auto i:items)out.push_back(host(slots_[i.slot]->decode_step(i.token)));return out; // CPU diagnostic, NOT GPU batching
    }
    void reset(std::size_t s)noexcept override{if(s<slots_.size())slots_[s]->reset();}
};
#ifdef DATA_BATCH_CUDA
class GPU final:public BatchBackend {
    cuda::DeviceWeights weights_;std::unique_ptr<BatchBackend> impl_;
public:
    GPU(const std::filesystem::path& p,std::size_t slots):weights_(ModelWeights::load(p)),impl_(cuda::opt::make_cuda_batch(weights_,slots)){}
    std::size_t context()const noexcept override{return impl_->context();}std::size_t vocab()const noexcept override{return impl_->vocab();}std::size_t cache_bytes()const noexcept override{return impl_->cache_bytes();}
    std::vector<float> prefill(std::size_t s,const generation::IDs& ids)override{return impl_->prefill(s,ids);}
    std::vector<std::vector<float>> decode(const std::vector<DecodeItem>& ids)override{return impl_->decode(ids);}
    void reset(std::size_t s)noexcept override{impl_->reset(s);}
};
#endif
}
std::unique_ptr<BatchBackend> make_batch_backend(const std::filesystem::path& p,const std::string& backend,std::size_t slots){
    if(!slots||slots>16)throw std::invalid_argument("slots outside 1..16");
    if(backend=="cpu-seq")return std::make_unique<CPU>(p,slots);
#ifdef DATA_BATCH_CUDA
    if(backend=="cuda-batch")return std::make_unique<GPU>(p,slots);
#endif
    throw std::invalid_argument("unsupported batch backend");
}
}
