#pragma once
#include "data/cpu_ops.hpp"
#include "data/thread_pool.hpp"
namespace data::inference::mt {
using cpu::Matrix;
// Pool is borrowed, must outlive Ops. Methods are synchronous. Outputs must not
// alias buffers modified by another caller. Independent callers may share pool.
class Ops {
public:
    explicit Ops(ThreadPool& pool):pool_(pool){}
    Matrix embedding(const std::vector<std::int32_t>& tokens,TensorView tw,TensorView pw,std::size_t pos=0) const;
    Matrix linear(const Matrix& x,TensorView w,const TensorView* b=nullptr) const;
    Matrix layer_norm(const Matrix& x,TensorView w,TensorView b) const;
    Matrix causal_conv(const Matrix& x,TensorView w,TensorView b) const;
    Matrix causal_attention(const Matrix& qkv,std::size_t heads,std::size_t window=0) const;
    // Softmax reduction remains sequential per independent attention head/query.
    void gelu_inplace(Matrix& x) const;
    void add_inplace(Matrix& dst,const Matrix& src) const;
private:
    ThreadPool& pool_;
};
}
