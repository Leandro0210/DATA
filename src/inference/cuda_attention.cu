#include "data/cuda_attention.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
namespace data::inference::cuda {
namespace {
using size=std::size_t;
constexpr unsigned threads=256;
size product(size a,size b){
    if(!a||!b)throw std::invalid_argument("empty attention extent");
    if(a>std::numeric_limits<size>::max()/b)throw std::overflow_error("attention extent");
    return a*b;
}
unsigned blocks(size n){return static_cast<unsigned>(std::min<size>(65535,1+(n-1)/threads));}
void launch_check(){auto e=cudaGetLastError();if(e!=cudaSuccess)throw std::runtime_error(std::string("attention launch: ")+cudaGetErrorString(e));}
__device__ size begin_index(){return static_cast<size>(blockIdx.x)*blockDim.x+threadIdx.x;}
__device__ size stride(){return static_cast<size>(gridDim.x)*blockDim.x;}
__device__ size first_key(size q,size window){return window&&q>=window?q-window+1:0;}
__global__ void scores_kernel(const float* qkv,float* scores,size n,size d,size hd,size count,size window,float scale){
    for(size i=begin_index();i<count;i+=stride()){
        const size k=i%n,row=i/n,q=row%n,h=row/n;
        if(k>q||k<first_key(q,window)){scores[i]=0.0f;continue;}
        const float* query=qkv+q*(3*d)+h*hd;
        const float* key=qkv+k*(3*d)+d+h*hd;
        float dot=0;for(size j=0;j<hd;++j)dot+=query[j]*key[j];
        scores[i]=dot*scale;
    }
}
__global__ void masked_softmax_kernel(float* scores,size n,size rows,size window){
    for(size r=begin_index();r<rows;r+=stride()){
        const size q=r%n,first=first_key(q,window);
        float* a=scores+r*n;float maximum=a[first];
        for(size k=first+1;k<=q;++k)if(a[k]>maximum)maximum=a[k];
        float sum=0;
        for(size k=first;k<=q;++k){a[k]=expf(a[k]-maximum);sum+=a[k];}
        for(size k=first;k<=q;++k)a[k]/=sum;
        // Masked entries were explicitly zeroed by scores_kernel.
    }
}
__global__ void values_kernel(const float* qkv,const float* probs,float* y,size n,size d,size hd,size window){
    for(size i=begin_index();i<n*d;i+=stride()){
        const size q=i/d,c=i%d,h=c/hd;
        const float* a=probs+(h*n+q)*n;
        float sum=0;
        for(size k=first_key(q,window);k<=q;++k)sum+=a[k]*qkv[k*(3*d)+2*d+c];
        y[i]=sum;
    }
}
}
Matrix causal_attention(const Matrix& qkv,size heads,size window){
    const size n=qkv.rows(),cols=qkv.cols();
    if(!qkv.data()||cols%3||qkv.size()!=product(n,cols))throw std::invalid_argument("invalid packed QKV");
    const size d=cols/3;
    if(!heads||d%heads)throw std::invalid_argument("invalid attention head count");
    const size hd=d/heads,rows=product(heads,n),count=product(rows,n);
    Matrix scores(rows,n),y(n,d);
    const float scale=1.0f/std::sqrt(static_cast<float>(hd));
    scores_kernel<<<blocks(count),threads>>>(qkv.data(),scores.data(),n,d,hd,count,window,scale);launch_check();
    masked_softmax_kernel<<<blocks(rows),threads>>>(scores.data(),n,rows,window);launch_check();
    values_kernel<<<blocks(y.size()),threads>>>(qkv.data(),scores.data(),y.data(),n,d,hd,window);launch_check();
    synchronize(); // check execution before releasing scratch
    return y;
}
}
