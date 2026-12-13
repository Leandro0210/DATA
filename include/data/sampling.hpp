#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace data::inference::sampling {
struct Options {
    double temperature = 0.0; // zero: greedy; positive: categorical
    std::size_t top_k = 0;    // zero: disabled
    double top_p = 1.0;      // (0,1], applied after top-k
};
struct Candidate { std::int32_t token; double probability; };
using Distribution = std::vector<Candidate>;
// Finite FP32 logits; ties ordered by ascending token ID. Probabilities FP64.
Distribution distribution(const float* logits, std::size_t count, Options options);
// Select with a caller-provided uniform in [0,1); validates the distribution.
std::int32_t sample_at(const Distribution& probabilities, double uniform);
// SplitMix64, independent request-local state, stable integer-to-double mapping.
class Sampler {
public:
    explicit Sampler(std::uint64_t seed) noexcept : state_(seed) {}
    double next_uniform() noexcept;
    std::int32_t sample(const float* logits, std::size_t count, Options options);
private:
    std::uint64_t state_;
};
}
