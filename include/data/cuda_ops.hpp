#pragma once
#include "data/weights.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace data::inference::cuda {
// Single CUDA device, calling thread's default stream. Owners must outlive queued work.
// No device change while owners are live; no simultaneous mutation of a buffer.
class Buffer {
public:
    explicit Buffer(std::size_t count);
    ~Buffer() noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    std::size_t size() const noexcept { return count_; }
    float* data() noexcept { return ptr_; }
    const float* data() const noexcept { return ptr_; }
    void upload(const float* src, std::size_t count);
    void download(float* dst, std::size_t count) const;
private:
    float* ptr_ = nullptr;
    std::size_t count_ = 0;
};
// Borrowed device pointer; shape/count validated, allocation/lifetime is caller contract.
struct DeviceTensor {
    const float* data;
    std::size_t rank, rows, cols, count;
};
class DeviceWeights {
public:
    explicit DeviceWeights(const ModelWeights& host);
    const Config& config() const noexcept { return cfg_; }
    std::size_t bytes() const noexcept { return payload_.size()*sizeof(float); }
    // Diagnostic only; verifies the full contiguous device payload.
    void download(float* dst,std::size_t count) const { payload_.download(dst,count); }
    DeviceTensor tensor(std::size_t index) const;
    DeviceTensor token_embedding() const { return tensor(0); }
    DeviceTensor position_embedding() const { return tensor(1); }
    DeviceTensor layer(std::size_t index, LayerTensor which) const;
    DeviceTensor final_norm_weight() const { return tensor(specs_.size()-2); }
    DeviceTensor final_norm_bias() const { return tensor(specs_.size()-1); }
private:
    Config cfg_;
    std::vector<TensorSpec> specs_;
    Buffer payload_;
};
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols);
    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t size() const noexcept { return buffer_.size(); }
    float* data() noexcept { return buffer_.data(); }
    const float* data() const noexcept { return buffer_.data(); }
    void upload(const float* src, std::size_t count) { buffer_.upload(src,count); }
    void download(float* dst, std::size_t count) const { buffer_.download(dst,count); }
private:
    std::size_t rows_,cols_;
    Buffer buffer_;
};
// Matrix storage is uninitialized. Kernels fully write outputs before reading them.
// Finite FP32 inputs/intermediates required; no device-side finite scan in hot path.
// Transfers are synchronous, kernels enqueue in the default stream; synchronize() checks execution errors.
void synchronize();
Matrix embedding(const std::vector<std::int32_t>& tokens, DeviceTensor tw, DeviceTensor pw, std::size_t pos=0);
Matrix linear(const Matrix& x, DeviceTensor w, const DeviceTensor* b=nullptr);
Matrix layer_norm(const Matrix& x, DeviceTensor w, DeviceTensor b);
Matrix causal_conv(const Matrix& x, DeviceTensor w, DeviceTensor b);
void gelu_inplace(Matrix& x);
void add_inplace(Matrix& dst,const Matrix& src);
void softmax_rows_inplace(Matrix& x);
}
