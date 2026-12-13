#pragma once
#include "data/cuda_ops.hpp"
namespace data::inference::cuda::opt {
// FP32 default-stream operations. Output must not alias inputs or weight storage.
void layer_norm_into(const Matrix& x,DeviceTensor w,DeviceTensor b,Matrix& out);
Matrix layer_norm(const Matrix& x,DeviceTensor w,DeviceTensor b);
void softmax_rows_inplace(Matrix& x);
// Shared scores per query/head; at most 4096 visible keys, no global score matrix.
void causal_attention_into(const Matrix& qkv,std::size_t heads,std::size_t window,Matrix& out);
Matrix causal_attention(const Matrix& qkv,std::size_t heads,std::size_t window=0);
// qkv is [1,3D], cache buffers [capacity,D], valid rows [0,position] inclusive.
// Caller must have stored current K/V before this call; unused cache rows are never read.
void cached_attention_into(const Matrix& qkv,const Buffer& keys,const Buffer& values,
    std::size_t position,std::size_t heads,std::size_t window,Matrix& out);
Matrix cached_attention(const Matrix& qkv,const Buffer& keys,const Buffer& values,
    std::size_t position,std::size_t heads,std::size_t window=0);
}
