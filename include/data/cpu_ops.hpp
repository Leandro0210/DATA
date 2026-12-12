#pragma once
#include "data/weights.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace data::inference::cpu {
// Dense row-major activations [tokens, features]. No implicit broadcasting.
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols);
    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t size() const noexcept { return values_.size(); }
    float* data() noexcept { return values_.data(); }
    const float* data() const noexcept { return values_.data(); }
    float* row(std::size_t i);
    const float* row(std::size_t i) const;
private:
    std::size_t rows_, cols_;
    std::vector<float> values_;
};
Matrix embedding(const std::vector<std::int32_t>& tokens, TensorView token_weights,
                 TensorView position_weights, std::size_t first_position=0);
// X [N,I], W [O,I], optional b [O]. Computes X * W^T + b.
Matrix linear(const Matrix& x, TensorView weights, const TensorView* bias=nullptr);
Matrix layer_norm(const Matrix& x, TensorView weight, TensorView bias);
Matrix causal_conv(const Matrix& x, TensorView weight, TensorView bias);
void softmax(float* values, std::size_t count);
// QKV [N,3D], all Q then K then V per row; heads contiguous in each segment.
Matrix causal_attention(const Matrix& qkv, std::size_t heads, std::size_t window=0);
void gelu_inplace(Matrix& x);
void add_inplace(Matrix& dst, const Matrix& src);
}
