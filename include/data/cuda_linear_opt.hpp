#pragma once
#include "data/cuda_ops.hpp"

namespace data::inference::cuda::opt {
// Same row-major X[N,I], W[O,I] contract as cuda::linear. FP32, no FMA.
// Device tensors and matrices must be valid and nonoverlapping with output.
// All work is enqueued on the calling thread's default stream.
enum class LinearAlgorithm { automatic, tile8, tile16, tile32, warp128, warp256 };
void linear_into(const Matrix& x, DeviceTensor w, const DeviceTensor* b, Matrix& out,
                 LinearAlgorithm algorithm=LinearAlgorithm::automatic);
Matrix linear(const Matrix& x, DeviceTensor w, const DeviceTensor* b=nullptr,
              LinearAlgorithm algorithm=LinearAlgorithm::automatic);
}
