#pragma once
#include "data/cuda_ops.hpp"
#include "data/batch_backend.hpp"
namespace data::inference::cuda::opt {
// Slot-major persistent KV and convolution state. All calls on one owner thread.
// Decode performs one shared matrix projection per layer, not one per sequence.
std::unique_ptr<server::BatchBackend> make_cuda_batch(const DeviceWeights& weights,std::size_t slots);
}
