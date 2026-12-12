#pragma once
#include "data/cuda_attention.hpp"
#include <memory>
namespace data::inference::cuda {
// All activations/logits remain on device; caller downloads only when needed.
Matrix forward(const DeviceWeights& model,const std::vector<std::int32_t>& tokens);
Matrix prefill(const DeviceWeights& model,const std::vector<std::int32_t>& tokens);
// Single request, single device/default stream. Weights must outlive state, not move.
// Not thread-safe; reset is logical, not secure erasure.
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
    void reset() noexcept {pos_=0;}
    Matrix prefill(const std::vector<std::int32_t>& tokens);
    Matrix decode_step(std::int32_t token);
private:
    struct Layer;
    const DeviceWeights& model_;
    std::vector<std::unique_ptr<Layer>> layers_;
    std::size_t pos_=0;
};
std::vector<std::int32_t> greedy_generate(InferenceState& state,const std::vector<std::int32_t>& prompt,std::size_t count);
// Explicit host boundary: synchronous copy and finite check.
std::vector<float> download_logits(const Matrix& logits);
}
