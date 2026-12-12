#include "data/cuda_ops.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace data::inference::cuda {
namespace {
using size = std::size_t;
constexpr unsigned threads=256;
void check(cudaError_t status,const char* what) {
    if(status!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(status));
}
size area(size r,size c) {
    if(!r||!c) throw std::invalid_argument("empty matrix");
    if(r>std::numeric_limits<size>::max()/c) throw std::overflow_error("matrix area");
    return r*c;
}
size bytes(size n) {
    if(!n) throw std::invalid_argument("empty buffer");
    if(n>std::numeric_limits<size>::max()/sizeof(float)) throw std::overflow_error("buffer bytes");
    return n*sizeof(float);
}
unsigned blocks(size n) { return static_cast<unsigned>(std::min<size>(65535,1+(n-1)/threads)); }
void launch_check() { check(cudaGetLastError(),"CUDA kernel launch"); }
void matrix_view(DeviceTensor t) {
    if(!t.data||t.rank!=2||t.count!=area(t.rows,t.cols)) throw std::invalid_argument("invalid matrix tensor");
}
void vector_view(DeviceTensor t,size n) {
    if(!t.data||t.rank!=1||t.rows!=n||t.cols!=1||t.count!=n) throw std::invalid_argument("invalid vector tensor");
}
void valid(const Matrix& x) {
    if(!x.data()||x.size()!=area(x.rows(),x.cols())) throw std::invalid_argument("invalid device matrix");
}
// Separate integer allocation, because token IDs are not FP32 values.
struct TokenBuffer {
    std::int32_t* ptr=nullptr;
    explicit TokenBuffer(size n) {
        if(!n||n>std::numeric_limits<size>::max()/sizeof(std::int32_t)) throw std::invalid_argument("token buffer size");
        check(cudaMalloc(reinterpret_cast<void**>(&ptr),n*sizeof(std::int32_t)),"cudaMalloc tokens");
    }
    ~TokenBuffer(){if(ptr) (void)cudaFree(ptr);}
    TokenBuffer(const TokenBuffer&)=delete;
    TokenBuffer& operator=(const TokenBuffer&)=delete;
};
__device__ size begin_index(){return static_cast<size>(blockIdx.x)*blockDim.x+threadIdx.x;}
__device__ size stride(){return static_cast<size>(gridDim.x)*blockDim.x;}
__global__ void embed_kernel(const std::int32_t* ids,const float* tw,const float* pw,float* y,size n,size d,size pos){
    for(size i=begin_index();i<n*d;i+=stride()) {const size r=i/d,c=i%d;y[i]=tw[static_cast<size>(ids[r])*d+c]+pw[(pos+r)*d+c];}
}
__global__ void linear_kernel(const float* x,const float* w,const float* b,float* y,size n,size in,size out){
    for(size i=begin_index();i<n*out;i+=stride()) {
        const size r=i/out,o=i%out;float sum=0;
        for(size j=0;j<in;++j) sum+=x[r*in+j]*w[o*in+j];
        y[i]=sum+(b?b[o]:0.0f);
    }
}
__global__ void norm_kernel(const float* x,const float* w,const float* b,float* y,size n,size d){
    for(size r=begin_index();r<n;r+=stride()) {
        const float* a=x+r*d;float* dst=y+r*d;float mean=0,var=0;
        for(size j=0;j<d;++j) mean+=a[j];
        mean/=static_cast<float>(d);
        for(size j=0;j<d;++j){float delta=a[j]-mean;var+=delta*delta;}
        var/=static_cast<float>(d);const float inv=1.0f/sqrtf(var+1e-5f);
        for(size j=0;j<d;++j) dst[j]=(a[j]-mean)*inv*w[j]+b[j];
    }
}
__global__ void conv_kernel(const float* x,const float* w,const float* b,float* y,size n,size d,size width){
    for(size i=begin_index();i<n*d;i+=stride()) {
        const size r=i/d,c=i%d,first=r>=width-1?0:width-1-r;float sum=0;
        for(size j=first;j<width;++j) sum+=w[c*width+j]*x[(r-(width-1-j))*d+c];
        y[i]=sum+b[c];
    }
}
__global__ void gelu_kernel(float* x,size n){
    for(size i=begin_index();i<n;i+=stride()) {float v=x[i];x[i]=0.5f*v*(1.0f+erff(v*0.7071067811865475244f));}
}
__global__ void add_kernel(float* x,const float* y,size n){
    for(size i=begin_index();i<n;i+=stride()) x[i]+=y[i];
}
__global__ void softmax_kernel(float* x,size n,size d){
    for(size r=begin_index();r<n;r+=stride()) {
        float* a=x+r*d;float max=a[0];
        for(size j=1;j<d;++j) if(a[j]>max) max=a[j];
        float sum=0;
        for(size j=0;j<d;++j){a[j]=expf(a[j]-max);sum+=a[j];}
        for(size j=0;j<d;++j) a[j]/=sum;
    }
}
}
Buffer::Buffer(std::size_t count):count_(count){check(cudaMalloc(reinterpret_cast<void**>(&ptr_),bytes(count)),"cudaMalloc FP32");}
Buffer::~Buffer() noexcept {if(ptr_) (void)cudaFree(ptr_);}
Buffer::Buffer(Buffer&& o) noexcept:ptr_(std::exchange(o.ptr_,nullptr)),count_(std::exchange(o.count_,0)){}
Buffer& Buffer::operator=(Buffer&& o) noexcept {
    if(this!=&o){if(ptr_) (void)cudaFree(ptr_);ptr_=std::exchange(o.ptr_,nullptr);count_=std::exchange(o.count_,0);}return *this;
}
void Buffer::upload(const float* src,std::size_t n){
    if(!ptr_||!src||n!=count_) throw std::invalid_argument("upload size/pointer");
    check(cudaMemcpy(ptr_,src,bytes(n),cudaMemcpyHostToDevice),"upload FP32");
}
void Buffer::download(float* dst,std::size_t n) const {
    if(!ptr_||!dst||n!=count_) throw std::invalid_argument("download size/pointer");
    check(cudaMemcpy(dst,ptr_,bytes(n),cudaMemcpyDeviceToHost),"download FP32");
}
DeviceWeights::DeviceWeights(const ModelWeights& host):cfg_(host.config()),specs_(host.specs()),payload_(host.parameter_count()){
    payload_.upload(host.data(),host.parameter_count());
}
DeviceTensor DeviceWeights::tensor(std::size_t i) const {
    const auto& s=specs_.at(i);
    if(!payload_.data()||s.offset>payload_.size()||s.count>payload_.size()-s.offset) throw std::logic_error("invalid device weight storage");
    return {payload_.data()+s.offset,s.rank,s.rows,s.cols,s.count};
}
DeviceTensor DeviceWeights::layer(std::size_t i,LayerTensor which) const {
    const auto t=static_cast<std::size_t>(which);
    if(i>=static_cast<std::size_t>(cfg_.n_layers)||t>=16) throw std::out_of_range("layer tensor");
    return tensor(2+i*16+t);
}
Matrix::Matrix(std::size_t rows,std::size_t cols):rows_(rows),cols_(cols),buffer_(area(rows,cols)){}
void synchronize(){check(cudaDeviceSynchronize(),"CUDA execution");}
Matrix embedding(const std::vector<std::int32_t>& ids,DeviceTensor tw,DeviceTensor pw,std::size_t pos){
    matrix_view(tw);matrix_view(pw);
    if(tw.cols!=pw.cols||pos>pw.rows||ids.size()>pw.rows-pos) throw std::invalid_argument("embedding dimensions/position");
    for(auto id:ids) if(id<0||static_cast<size>(id)>=tw.rows) throw std::out_of_range("token ID");
    Matrix y(ids.size(),tw.cols);TokenBuffer tokens(ids.size());
    check(cudaMemcpy(tokens.ptr,ids.data(),ids.size()*sizeof(std::int32_t),cudaMemcpyHostToDevice),"upload tokens");
    embed_kernel<<<blocks(y.size()),threads>>>(tokens.ptr,tw.data,pw.data,y.data(),ids.size(),tw.cols,pos);launch_check();
    // TokenBuffer is temporary; synchronize before releasing it, including execution error propagation.
    synchronize();return y;
}
Matrix linear(const Matrix& x,DeviceTensor w,const DeviceTensor* b){
    valid(x);matrix_view(w);if(w.cols!=x.cols()) throw std::invalid_argument("linear dimensions");if(b) vector_view(*b,w.rows);
    Matrix y(x.rows(),w.rows);linear_kernel<<<blocks(y.size()),threads>>>(x.data(),w.data,b?b->data:nullptr,y.data(),x.rows(),x.cols(),w.rows);launch_check();return y;
}
Matrix layer_norm(const Matrix& x,DeviceTensor w,DeviceTensor b){
    valid(x);vector_view(w,x.cols());vector_view(b,x.cols());Matrix y(x.rows(),x.cols());
    norm_kernel<<<blocks(x.rows()),threads>>>(x.data(),w.data,b.data,y.data(),x.rows(),x.cols());launch_check();return y;
}
Matrix causal_conv(const Matrix& x,DeviceTensor w,DeviceTensor b){
    valid(x);matrix_view(w);vector_view(b,x.cols());if(w.rows!=x.cols()) throw std::invalid_argument("conv channels");Matrix y(x.rows(),x.cols());
    conv_kernel<<<blocks(y.size()),threads>>>(x.data(),w.data,b.data,y.data(),x.rows(),x.cols(),w.cols);launch_check();return y;
}
void gelu_inplace(Matrix& x){valid(x);gelu_kernel<<<blocks(x.size()),threads>>>(x.data(),x.size());launch_check();}
void add_inplace(Matrix& dst,const Matrix& src){valid(dst);valid(src);if(dst.rows()!=src.rows()||dst.cols()!=src.cols()) throw std::invalid_argument("residual dimensions");add_kernel<<<blocks(dst.size()),threads>>>(dst.data(),src.data(),dst.size());launch_check();}
void softmax_rows_inplace(Matrix& x){valid(x);softmax_kernel<<<blocks(x.rows()),threads>>>(x.data(),x.rows(),x.cols());launch_check();}
}
