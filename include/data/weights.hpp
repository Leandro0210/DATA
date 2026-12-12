#pragma once
#include "data/config.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

namespace data::inference {
// TLLM v1: rank-1 vectors or row-major rank-2 matrices.
struct TensorSpec {
    std::string name;
    std::size_t rank, rows, cols, offset, count; // offset in float elements, excluding header
};
// Borrowed read-only view: valid only while the owning ModelWeights storage lives
// and is not replaced or moved. Vector shape is [rows], with cols=1.
struct TensorView {
    const float* data;
    std::size_t rank, rows, cols, count;
    float at(std::size_t i) const;
    float at(std::size_t row, std::size_t col) const;
};
enum class LayerTensor : std::size_t {
    ln1_weight, ln1_bias, conv_weight, conv_bias, ln2_weight, ln2_bias,
    qkv_weight, qkv_bias, proj_weight, proj_bias, ln3_weight, ln3_bias,
    fc1_weight, fc1_bias, fc2_weight, fc2_bias
};
constexpr std::uint64_t default_max_weight_bytes = 2ULL * 1024 * 1024 * 1024;
class ModelWeights {
public:
    // Input must be a seekable binary stream. File length is checked before allocating payload.
    static ModelWeights read(std::istream& input, std::uint64_t max_bytes=default_max_weight_bytes);
    static ModelWeights load(const std::filesystem::path& path, std::uint64_t max_bytes=default_max_weight_bytes);
    // Diagnostic serialization; preserves exact finite float bits, including signed zero.
    void write(std::ostream& output) const;
    const Config& config() const noexcept { return cfg_; }
    const std::vector<TensorSpec>& specs() const noexcept { return specs_; }
    const float* data() const noexcept { return values_.data(); }
    std::size_t parameter_count() const noexcept { return values_.size(); }
    std::uint64_t file_bytes() const noexcept { return 36ULL + 4ULL * values_.size(); }
    TensorView tensor(std::size_t index) const;
    TensorView token_embedding() const { return tensor(0); }
    TensorView position_embedding() const { return tensor(1); }
    TensorView layer(std::size_t index, LayerTensor which) const;
    TensorView final_norm_weight() const { return tensor(specs_.size()-2); }
    TensorView final_norm_bias() const { return tensor(specs_.size()-1); }
private:
    ModelWeights() = default;
    Config cfg_;
    std::vector<TensorSpec> specs_;
    std::vector<float> values_;
};
} // namespace data::inference
