#pragma once
#include "data/bpe.hpp"
#include "data/sampling.hpp"
#include <functional>
#include <string>
#include <vector>
namespace data::inference::generation {
using IDs = std::vector<std::int32_t>;
struct Options {
    std::size_t max_new_tokens=32;
    sampling::Options sampling;
    std::uint64_t seed=1337;
    bool capture_logits=false;
};
// Callbacks return host-ready logits. Each invocation owns its sampler; caller
// owns a fresh/reset backend state and serializes device access as appropriate.
struct Backend {
    std::size_t context,vocab;
    std::function<std::vector<float>(const IDs&)> prefill;
    std::function<std::vector<float>(std::int32_t)> decode;
    std::function<std::size_t()> position;
};
struct Result {
    IDs prompt_ids,generated_ids;
    std::string continuation;
    std::size_t position=0;
    std::string stop_reason;
    std::vector<std::vector<float>> logits;
};
Result generate(const std::string& prompt,const std::vector<bpe::Merge>& merges,const Backend& backend,Options options);
}
