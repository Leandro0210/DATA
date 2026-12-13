#include "data/cuda_norm_attention_opt.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
namespace data::inference::cuda::opt {
namespace {
using size=std::size_t;
constexpr unsigned nt=128;
constexpr size max_visible=4096;
// Round the physical allocation up to four FP32 elements. Logical visibility
// is unchanged. All padding for a query is initialized before it is consumed.
__host__ __device__ constexpr size score_capacity(size count){return (count+3)/4*4;}
void valid(const Matrix& x){if(!x.data()||!x.rows()||!x.cols()||x.rows()>std::numeric_limits<size>::max()/x.cols()||x.size()!=x.rows()*x.cols())throw std::invalid_argument("invalid matrix");}
void output(const Matrix& x,const Matrix& y,size cols){valid(x);valid(y);if(x.data()==y.data()||x.rows()!=y.rows()||y.cols()!=cols)throw std::invalid_argument("output shape/alias");}
void vector_view(DeviceTensor t,size d){if(!t.data||t.rank!=1||t.rows!=d||t.cols!=1||t.count!=d)throw std::invalid_argument("norm vector");}
unsigned blocks(size n){return static_cast<unsigned>(std::min<size>(65535,n));}
void launched(){auto e=cudaGetLastError();if(e!=cudaSuccess)throw std::runtime_error(std::string("optimized norm/attention launch: ")+cudaGetErrorString(e));}
// All threads call each reduction. Final barrier prevents reuse before every reader loads s[0].
template<bool Max> __device__ float reduce(float v,float* s){
    unsigned lane=threadIdx.x;s[lane]=v;__syncthreads();
    for(unsigned step=nt/2;step;step/=2){if(lane<step)s[lane]=Max?fmaxf(s[lane],s[lane+step]):s[lane]+s[lane+step];__syncthreads();}
    float result=s[0];__syncthreads();return result;
}
__global__ void norm(const float* x,const float* w,const float* b,float* y,size n,size d){
    __shared__ float s[nt];
    for(size r=blockIdx.x;r<n;r+=gridDim.x){
        const float* a=x+r*d;float sum=0;
        for(size j=threadIdx.x;j<d;j+=nt)sum+=a[j];
        float mean=reduce<false>(sum,s)/static_cast<float>(d);sum=0;
        for(size j=threadIdx.x;j<d;j+=nt){float v=a[j]-mean;sum+=v*v;}
        float inv=1.0f/sqrtf(reduce<false>(sum,s)/static_cast<float>(d)+1e-5f);
        for(size j=threadIdx.x;j<d;j+=nt)y[r*d+j]=(a[j]-mean)*inv*w[j]+b[j];
        __syncthreads();
    }
}
__global__ void softmax(float* x,size n,size d){
    __shared__ float s[nt];
    for(size r=blockIdx.x;r<n;r+=gridDim.x){float* a=x+r*d;float m=-CUDART_INF_F;
        for(size j=threadIdx.x;j<d;j+=nt)m=fmaxf(m,a[j]);
        m=reduce<true>(m,s);float sum=0;
        for(size j=threadIdx.x;j<d;j+=nt){float v=expf(a[j]-m);a[j]=v;sum+=v;}
        sum=reduce<false>(sum,s);
        for(size j=threadIdx.x;j<d;j+=nt)a[j]/=sum;
        __syncthreads();
    }
}
// A block owns one query/head. Scores and probabilities stay in shared memory.
// Packed prefill uses K/V strided by 3D; incremental mode uses token-major cache.
__global__ void attention(const float* qkv,const float* keys,const float* vals,float* y,size n,size d,size heads,size window,size position,bool cached,float scale){
    extern __shared__ float score_storage[];
    // Explicit scalar accesses: avoid widened shared reads across short rows.
    volatile float* scores=score_storage;
    __shared__ float s[nt];const size hd=d/heads;
    for(size task=blockIdx.x;task<n*heads;task+=gridDim.x){
        const size r=task/heads,h=task%heads,off=h*hd,t=cached?position:r;
        const size first=window&&t>=window?t-window+1:0,count=t-first+1;
        const float* q=qkv+r*3*d+off;float m=-CUDART_INF_F;
        for(size j=count+threadIdx.x;j<score_capacity(count);j+=nt) scores[j]=0.0f;
        #pragma unroll 1
        for(size j=threadIdx.x;j<count;j+=nt){const size k=first+j;const float* key=cached?keys+k*d+off:qkv+k*3*d+d+off;float dot=0;
            for(size c=0;c<hd;++c)dot+=q[c]*key[c];
            float v=dot*scale;scores[j]=v;m=fmaxf(m,v);
        }
        m=reduce<true>(m,s);float sum=0;
        #pragma unroll 1
        for(size j=threadIdx.x;j<count;j+=nt){float v=expf(scores[j]-m);scores[j]=v;sum+=v;}
        sum=reduce<false>(sum,s);
        #pragma unroll 1
        for(size j=threadIdx.x;j<count;j+=nt)scores[j]/=sum;
        __syncthreads();
        for(size c=threadIdx.x;c<hd;c+=nt){
            float v=0;
            #pragma unroll 1
            for(size j=0;j<count;++j){
                const float probability=scores[j];
                size k=first+j;
                const float* val=cached?vals+k*d+off:qkv+k*3*d+2*d+off;
                v+=probability*val[c];
            }
            y[r*d+off+c]=v;
        }
        __syncthreads();
    }
}
size dimension(const Matrix& qkv,size heads){valid(qkv);if(qkv.cols()%3||!heads||qkv.cols()/3%heads)throw std::invalid_argument("QKV/head dimensions");return qkv.cols()/3;}
size visible(size n,size window){size count=window?std::min(n,window):n;if(count>max_visible)throw std::invalid_argument("optimized attention supports at most 4096 visible keys");return count;}
}
void layer_norm_into(const Matrix& x,DeviceTensor w,DeviceTensor b,Matrix& out){output(x,out,x.cols());vector_view(w,x.cols());vector_view(b,x.cols());if(out.data()==w.data||out.data()==b.data)throw std::invalid_argument("norm weight alias");norm<<<blocks(x.rows()),nt>>>(x.data(),w.data,b.data,out.data(),x.rows(),x.cols());launched();}
Matrix layer_norm(const Matrix& x,DeviceTensor w,DeviceTensor b){valid(x);Matrix y(x.rows(),x.cols());layer_norm_into(x,w,b,y);return y;}
void softmax_rows_inplace(Matrix& x){valid(x);softmax<<<blocks(x.rows()),nt>>>(x.data(),x.rows(),x.cols());launched();}
void causal_attention_into(const Matrix& qkv,size heads,size window,Matrix& out){size d=dimension(qkv,heads);output(qkv,out,d);size count=visible(qkv.rows(),window);attention<<<blocks(qkv.rows()*heads),nt,score_capacity(count)*sizeof(float)>>>(qkv.data(),nullptr,nullptr,out.data(),qkv.rows(),d,heads,window,0,false,1.0f/std::sqrt(static_cast<float>(d/heads)));launched();}
Matrix causal_attention(const Matrix& qkv,size heads,size window){size d=dimension(qkv,heads);visible(qkv.rows(),window);Matrix y(qkv.rows(),d);causal_attention_into(qkv,heads,window,y);return y;}
void cached_attention_into(const Matrix& qkv,const Buffer& keys,const Buffer& vals,size pos,size heads,size window,Matrix& out){size d=dimension(qkv,heads);output(qkv,out,d);if(qkv.rows()!=1||!keys.data()||!vals.data()||keys.size()!=vals.size()||keys.size()%d||pos>=keys.size()/d||out.data()==keys.data()||out.data()==vals.data())throw std::invalid_argument("cached attention shape/position");size count=visible(pos+1,window);attention<<<blocks(heads),nt,score_capacity(count)*sizeof(float)>>>(qkv.data(),keys.data(),vals.data(),out.data(),1,d,heads,window,pos,true,1.0f/std::sqrt(static_cast<float>(d/heads)));launched();}
Matrix cached_attention(const Matrix& qkv,const Buffer& keys,const Buffer& vals,size pos,size heads,size window){size d=dimension(qkv,heads);Matrix y(1,d);cached_attention_into(qkv,keys,vals,pos,heads,window,y);return y;}
}
