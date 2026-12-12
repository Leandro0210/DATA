#pragma once
#include "data/cpu_ops.hpp"

namespace data::inference::cpu {
// Stateless, single-sequence FP32 baseline. ModelWeights remains immutable.
// Input positions start at zero. Empty, invalid or over-context prompts fail.
Matrix forward(const ModelWeights& model, const std::vector<std::int32_t>& tokens);
// Returns [1,V], projecting only the final hidden row. No persistent KV cache yet.
Matrix prefill(const ModelWeights& model, const std::vector<std::int32_t>& tokens);
}
