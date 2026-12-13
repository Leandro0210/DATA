#pragma once
#include "data/cuda_transformer.hpp"
#include <memory>
namespace data::inference::cuda::opt {
// Independent request state, one device/default stream. Weights must outlive state.
// Borrowed logits remain valid until the next mutating call or destruction.
// All public inference calls synchronize. No device allocations in decode after construction.
Matrix forward(const DeviceWeights& model,const std::vector<std::int32_t>& tokens);
Matrix prefill(const DeviceWeights& model,const std::vector<std::int32_t>& tokens);
class InferenceState {
public:
    explicit InferenceState(const DeviceWeights& model);
    InferenceState(DeviceWeights&&)=delete;
    InferenceState(const DeviceWeights&&)=delete;
    ~InferenceState();
    InferenceState(const InferenceState&)=delete;
    InferenceState& operator=(const InferenceState&)=delete;
    std::size_t position() const noexcept {return pos_;}
    std::size_t capacity() const noexcept;
    std::size_t cache_bytes() const noexcept;
    std::size_t workspace_bytes() const noexcept;
    std::size_t workspace_rebuilds() const noexcept {return rebuilds_;}
    void reset() noexcept {pos_=0;}
    // Prepare a prompt workspace outside timed regions if desired. No cache changes.
    void prepare(std::size_t prompt_length);
    const Matrix& prefill(const std::vector<std::int32_t>& tokens);
    const Matrix& decode_step(std::int32_t token);
private:
    struct Layer;
    struct Workspace;
    const DeviceWeights& model_;
    std::vector<std::unique_ptr<Layer>> layers_;
    std::unique_ptr<Workspace> decode_,prompt_;
    std::size_t pos_=0,rebuilds_=0;
};
std::vector<std::int32_t> greedy_generate(InferenceState& state,const std::vector<std::int32_t>& prompt,std::size_t count);
}
