#pragma once
#include "data/cpu_transformer.hpp"

namespace data::inference::cpu {
// Single-request state. The immutable model must outlive this object and must
// not be moved/replaced. Different states may share it; one state is not thread-safe.
class InferenceState {
public:
    explicit InferenceState(const ModelWeights& model);
    InferenceState(ModelWeights&&) = delete;
    InferenceState(const ModelWeights&&) = delete;
    InferenceState(const InferenceState&) = delete;
    InferenceState& operator=(const InferenceState&) = delete;
    std::size_t position() const noexcept { return pos_; }
    std::size_t cache_bytes() const noexcept;
    std::size_t capacity() const noexcept { return static_cast<std::size_t>(model_.config().context); }
    void reset() noexcept { pos_ = 0; }
    // Replaces previous sequence. Batched prefill, returns [1,V].
    Matrix prefill(const std::vector<std::int32_t>& tokens);
    // Consumes exactly one token at the current absolute position, returns [1,V].
    Matrix decode_step(std::int32_t token);
private:
    struct LayerCache { std::vector<float> keys, values, conv; };
    const ModelWeights& model_;
    std::vector<LayerCache> layers_;
    std::size_t pos_ = 0;
};
// New tokens only. At most context-prompt_length+1 predictions, with last
// predicted token not consumed by the state. Count 0 returns no tokens.
std::vector<std::int32_t> greedy_generate(InferenceState& state,
    const std::vector<std::int32_t>& prompt, std::size_t count);
}
