#pragma once
#include "data/cuda_ops.hpp"
namespace data::inference::cuda {
// QKV [N,3D], packed Q,K,V per token; output [N,D]. Scratch [heads*N,N].
// window=0: full causal; otherwise at most window visible tokens including self.
// Same device, default stream and finite FP32 contract as cuda_ops.hpp.
Matrix causal_attention(const Matrix& qkv,std::size_t heads,std::size_t window=0);
}
