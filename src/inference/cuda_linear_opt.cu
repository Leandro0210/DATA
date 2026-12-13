#include "data/cuda_linear_opt.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace data::inference::cuda::opt {
namespace {
using size=std::size_t;
size area(size r,size c){if(!r||!c||r>std::numeric_limits<size>::max()/c)throw std::invalid_argument("invalid matrix area");return r*c;}
size ceildiv(size x,size y){return 1+(x-1)/y;}
void validate(const Matrix& x,DeviceTensor w,const DeviceTensor* b){
    if(!x.data()||x.size()!=area(x.rows(),x.cols())||!w.data||w.rank!=2||w.count!=area(w.rows,w.cols)||w.cols!=x.cols())throw std::invalid_argument("linear shape");
    if(b&&(!b->data||b->rank!=1||b->rows!=w.rows||b->cols!=1||b->count!=w.rows))throw std::invalid_argument("linear bias shape");
}
// W is stored [out,in]. Both loads use consecutive k within each tile row.
// Padding the shared weight tile avoids stride-T bank conflicts on transposed reads.
template<unsigned T> __global__ void tiled(const float* x,const float* w,const float* b,float* y,size n,size in,size out,size tiles_x,size tiles){
    __shared__ float xs[T][T];
    __shared__ float ws[T][T+1];
    const unsigned tx=threadIdx.x,ty=threadIdx.y;
    for(size tile=blockIdx.x;tile<tiles;tile+=gridDim.x){
        const size r=(tile/tiles_x)*T+ty,o=(tile%tiles_x)*T+tx,wr=(tile%tiles_x)*T+ty;
        float sum=0;
        for(size k=0;k<in;k+=T){
            xs[ty][tx]=(r<n&&k+tx<in)?x[r*in+k+tx]:0.0f;
            ws[ty][tx]=(wr<out&&k+tx<in)?w[wr*in+k+tx]:0.0f;
            __syncthreads();
            #pragma unroll
            for(unsigned j=0;j<T;++j)sum+=xs[ty][j]*ws[tx][j];
            __syncthreads();
        }
        if(r<n&&o<out)y[r*out+o]=sum+(b?b[o]:0.0f);
        __syncthreads();
    }
}
// One complete warp per output; all lanes participate in every shuffle.
// For N=1, adjacent lanes read adjacent weights and x entries.
template<unsigned B> __global__ void gemv(const float* x,const float* w,const float* b,float* y,size in,size out){
    const unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(size o=static_cast<size>(blockIdx.x)*(B/32)+warp;o<out;o+=static_cast<size>(gridDim.x)*(B/32)){
        float sum=0;
        for(size k=lane;k<in;k+=32)sum+=x[k]*w[o*in+k];
        for(int delta=16;delta>0;delta/=2)sum+=__shfl_down_sync(0xffffffffu,sum,delta);
        if(lane==0)y[o]=sum+(b?b[o]:0.0f);
    }
}
template<unsigned T>void launch_tile(const Matrix& x,DeviceTensor w,const DeviceTensor* b,Matrix& y){
    const size tx=ceildiv(w.rows,T),tiles=area(ceildiv(x.rows(),T),tx);
    tiled<T><<<static_cast<unsigned>(std::min<size>(65535,tiles)),dim3(T,T)>>>(x.data(),w.data,b?b->data:nullptr,y.data(),x.rows(),x.cols(),w.rows,tx,tiles);
}
template<unsigned B>void launch_warp(const Matrix& x,DeviceTensor w,const DeviceTensor* b,Matrix& y){
    if(x.rows()!=1)throw std::invalid_argument("GEMV requires one row");
    gemv<B><<<static_cast<unsigned>(std::min<size>(65535,ceildiv(w.rows,B/32))),B>>>(x.data(),w.data,b?b->data:nullptr,y.data(),x.cols(),w.rows);
}
}
void linear_into(const Matrix& x,DeviceTensor w,const DeviceTensor* b,Matrix& y,LinearAlgorithm alg){
    validate(x,w,b);
    if(!y.data()||y.rows()!=x.rows()||y.cols()!=w.rows||y.size()!=area(y.rows(),y.cols())||y.data()==x.data()||y.data()==w.data||(b&&y.data()==b->data))throw std::invalid_argument("linear output shape/alias");
    if(alg==LinearAlgorithm::automatic)alg=x.rows()==1?LinearAlgorithm::warp128:LinearAlgorithm::tile16;
    switch(alg){
      case LinearAlgorithm::tile8:launch_tile<8>(x,w,b,y);break;
      case LinearAlgorithm::tile16:launch_tile<16>(x,w,b,y);break;
      case LinearAlgorithm::tile32:launch_tile<32>(x,w,b,y);break;
      case LinearAlgorithm::warp128:launch_warp<128>(x,w,b,y);break;
      case LinearAlgorithm::warp256:launch_warp<256>(x,w,b,y);break;
      default:throw std::invalid_argument("unknown linear algorithm");
    }
    const auto status=cudaGetLastError();if(status!=cudaSuccess)throw std::runtime_error(std::string("optimized linear launch: ")+cudaGetErrorString(status));
}
Matrix linear(const Matrix& x,DeviceTensor w,const DeviceTensor* b,LinearAlgorithm alg){
    validate(x,w,b);Matrix y(x.rows(),w.rows);linear_into(x,w,b,y,alg);return y;
}
}
