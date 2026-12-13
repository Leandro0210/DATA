#include "data/cuda_transformer_opt.hpp"
#include "data/cuda_linear_opt.hpp"
#include "data/cuda_norm_attention_opt.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
namespace data::inference::cuda::opt {
namespace {
using size=std::size_t;
constexpr unsigned threads=256;
size product(size a,size b){if(b&&a>std::numeric_limits<size>::max()/b)throw std::overflow_error("cache extent");return a*b;}
unsigned blocks(size n){return static_cast<unsigned>(std::min<size>(65535,1+(n-1)/threads));}
void check(cudaError_t e,const char* msg){if(e!=cudaSuccess)throw std::runtime_error(std::string(msg)+": "+cudaGetErrorString(e));}
void launched(){check(cudaGetLastError(),"transformer kernel launch");}
__device__ size start(){return static_cast<size>(blockIdx.x)*blockDim.x+threadIdx.x;}
__device__ size stride(){return static_cast<size>(gridDim.x)*blockDim.x;}
// Right-aligned, left-zero-padded normalized convolution history.
__global__ void history_kernel(const float* x,float* hist,size n,size d,size h){
    for(size i=start();i<h*d;i+=stride()){
        const size r=i/d,c=i%d;
        hist[i]=(h-r>n)?0.0f:x[(n-(h-r))*d+c];
    }
}
__global__ void store_kv(const float* qkv,float* keys,float* vals,size n,size d,size offset){
    for(size i=start();i<n*d;i+=stride()){
        const size r=i/d,c=i%d;
        keys[(offset+r)*d+c]=qkv[r*3*d+d+c];vals[(offset+r)*d+c]=qkv[r*3*d+2*d+c];
    }
}
// One channel per thread: no inter-thread history shift dependencies.
__global__ void conv_step_kernel(const float* x,float* hist,const float* w,const float* b,float* y,size d,size h,size t){
    for(size c=start();c<d;c+=stride()){
        float sum=0;const size first=t>=h?0:h-t;
        for(size j=first;j<h;++j)sum+=w[c*(h+1)+j]*hist[j*d+c];
        sum+=w[c*(h+1)+h]*x[c];y[c]+=sum+b[c];
        for(size j=1;j<h;++j)hist[(j-1)*d+c]=hist[j*d+c];
        if(h)hist[(h-1)*d+c]=x[c];
    }
}
// Fused depthwise causal convolution + residual; normalized input is separate.
__global__ void conv_residual(const float* n,const float* w,const float* b,float* x,size rows,size d,size width){
    for(size i=start();i<rows*d;i+=stride()){
        const size r=i/d,c=i%d,first=r>=width-1?0:width-1-r;float sum=0;
        for(size j=first;j<width;++j)sum+=w[c*width+j]*n[(r-(width-1-j))*d+c];
        x[i]+=sum+b[c];
    }
}
__global__ void embed_ids(const std::int32_t* ids,const float* tw,const float* pw,float* x,size rows,size d,size pos){
    for(size i=start();i<rows*d;i+=stride())x[i]=tw[static_cast<size>(ids[i/d])*d+i%d]+pw[(pos+i/d)*d+i%d];
}
struct Tokens {
    std::int32_t* ptr=nullptr;
    explicit Tokens(size n){check(cudaMalloc(reinterpret_cast<void**>(&ptr),product(n,sizeof(std::int32_t))),"allocate tokens");}
    ~Tokens(){if(ptr)(void)cudaFree(ptr);}
    Tokens(const Tokens&)=delete;Tokens& operator=(const Tokens&)=delete;
};
void validate_model(const DeviceWeights& m){
    const auto& c=m.config();c.validate();
    if((c.window?std::min(c.window,c.context):c.context)>4096)throw std::invalid_argument("optimized attention visible context exceeds 4096");
}
void validate(const DeviceWeights& m,const std::vector<std::int32_t>& ids,size pos=0){
    const auto& c=m.config();const size cap=c.context;
    if(ids.empty()||pos>cap||ids.size()>cap-pos)throw std::invalid_argument("prompt outside context");
    for(auto id:ids)if(id<0||id>=c.vocab_size)throw std::out_of_range("token ID");
}
// Fixed logical shapes, no reallocation during a run. Last-token projection uses GEMV.
struct Work {
    size rows;Tokens tokens;Matrix x,n,qkv,attn,tmp,ff,last,lastnorm,logits;
    Work(const Config& c,size r,bool full):rows(r),tokens(r),x(r,c.d_model),n(r,c.d_model),qkv(r,3ULL*c.d_model),attn(r,c.d_model),tmp(r,c.d_model),ff(r,4ULL*c.d_model),last(1,c.d_model),lastnorm(1,c.d_model),logits(full?r:1,c.vocab_size){}
    size bytes()const noexcept{return (x.size()+n.size()+qkv.size()+attn.size()+tmp.size()+ff.size()+last.size()+lastnorm.size()+logits.size())*sizeof(float)+rows*sizeof(std::int32_t);}
    void embed(const DeviceWeights& m,const std::vector<std::int32_t>& ids,size pos){
        check(cudaMemcpy(tokens.ptr,ids.data(),ids.size()*sizeof(std::int32_t),cudaMemcpyHostToDevice),"upload tokens");
        embed_ids<<<blocks(x.size()),threads>>>(tokens.ptr,m.token_embedding().data,m.position_embedding().data,x.data(),rows,x.cols(),pos);launched();
    }
    void block(const DeviceWeights& m,size i,Buffer* keys,Buffer* vals,Buffer* hist,size pos,bool incremental){
        const auto& c=m.config();const size d=c.d_model,h=c.conv_width-1;
        auto w=[&](LayerTensor t){return m.layer(i,t);};
        auto project=[&](const Matrix& a,LayerTensor wt,LayerTensor bt,Matrix& out){const auto b=w(bt);opt::linear_into(a,w(wt),&b,out);};
        opt::layer_norm_into(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias),n);
        if(incremental){conv_step_kernel<<<blocks(d),threads>>>(n.data(),hist?hist->data():nullptr,w(LayerTensor::conv_weight).data,w(LayerTensor::conv_bias).data,x.data(),d,h,pos);launched();}
        else {
            if(hist){history_kernel<<<blocks(h*d),threads>>>(n.data(),hist->data(),rows,d,h);launched();}
            conv_residual<<<blocks(x.size()),threads>>>(n.data(),w(LayerTensor::conv_weight).data,w(LayerTensor::conv_bias).data,x.data(),rows,d,c.conv_width);launched();
        }
        opt::layer_norm_into(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias),n);
        project(n,LayerTensor::qkv_weight,LayerTensor::qkv_bias,qkv);
        if(keys){store_kv<<<blocks(x.size()),threads>>>(qkv.data(),keys->data(),vals->data(),rows,d,pos);launched();}
        if(incremental)opt::cached_attention_into(qkv,*keys,*vals,pos,c.n_heads,c.window,attn);
        else opt::causal_attention_into(qkv,c.n_heads,c.window,attn);
        project(attn,LayerTensor::proj_weight,LayerTensor::proj_bias,tmp);add_inplace(x,tmp);
        opt::layer_norm_into(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias),n);
        project(n,LayerTensor::fc1_weight,LayerTensor::fc1_bias,ff);gelu_inplace(ff);
        project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias,tmp);add_inplace(x,tmp);
    }
    void finish(const DeviceWeights& m,bool full){
        if(full){opt::layer_norm_into(x,m.final_norm_weight(),m.final_norm_bias(),n);opt::linear_into(n,m.token_embedding(),nullptr,logits);}
        else {check(cudaMemcpyAsync(last.data(),x.data()+(rows-1)*x.cols(),last.size()*sizeof(float),cudaMemcpyDeviceToDevice),"last row copy");
            opt::layer_norm_into(last,m.final_norm_weight(),m.final_norm_bias(),lastnorm);opt::linear_into(lastnorm,m.token_embedding(),nullptr,logits);}
        synchronize();
    }
};
Matrix stateless(const DeviceWeights& m,const std::vector<std::int32_t>& ids,bool full){
    validate_model(m);validate(m,ids);Work w(m.config(),ids.size(),full);w.embed(m,ids,0);
    for(size i=0;i<static_cast<size>(m.config().n_layers);++i)w.block(m,i,nullptr,nullptr,nullptr,0,false);
    w.finish(m,full);return std::move(w.logits);
}
}
struct InferenceState::Layer {
    Buffer keys,vals;std::unique_ptr<Buffer> hist;
    Layer(size kv,size conv):keys(kv),vals(kv),hist(conv?std::make_unique<Buffer>(conv):nullptr){}
};
struct InferenceState::Workspace:Work {Workspace(const Config& c,size r):Work(c,r,false){}};
InferenceState::InferenceState(const DeviceWeights& m):model_(m){
    validate_model(m);const auto& c=m.config();const size d=c.d_model,n=c.context,h=c.conv_width-1,l=c.n_layers;
    const size kv=product(n,d),conv=product(h,d),kb=product(product(kv,2),l),cb=product(conv,l);
    if(cb>std::numeric_limits<size>::max()-kb||cb+kb>default_max_weight_bytes/sizeof(float))throw std::length_error("cache exceeds 2 GiB limit");
    layers_.reserve(l);for(size i=0;i<l;++i)layers_.push_back(std::make_unique<Layer>(kv,conv));
    decode_=std::make_unique<Workspace>(c,1);
}
InferenceState::~InferenceState()=default;
size InferenceState::capacity() const noexcept{return model_.config().context;}
size InferenceState::cache_bytes() const noexcept{size n=0;for(const auto& l:layers_)n+=l->keys.size()+l->vals.size()+(l->hist?l->hist->size():0);return n*sizeof(float);}
size InferenceState::workspace_bytes() const noexcept{return decode_->bytes()+(prompt_?prompt_->bytes():0);}
void InferenceState::prepare(size n){
    if(!n||n>capacity())throw std::invalid_argument("prompt workspace length");
    if(n==1)return;
    if(!prompt_||prompt_->rows!=n){auto next=std::make_unique<Workspace>(model_.config(),n);prompt_=std::move(next);++rebuilds_;}
}
Matrix forward(const DeviceWeights& m,const std::vector<std::int32_t>& ids){return stateless(m,ids,true);}
Matrix prefill(const DeviceWeights& m,const std::vector<std::int32_t>& ids){return stateless(m,ids,false);}
const Matrix& InferenceState::prefill(const std::vector<std::int32_t>& ids){
    validate(model_,ids);prepare(ids.size());auto& w=ids.size()==1?*decode_:*prompt_;pos_=0;w.embed(model_,ids,0);
    for(size i=0;i<layers_.size();++i){auto& l=*layers_[i];w.block(model_,i,&l.keys,&l.vals,l.hist.get(),0,false);}
    w.finish(model_,false);pos_=ids.size();return w.logits;
}
const Matrix& InferenceState::decode_step(std::int32_t token){
    const size t=pos_;if(!t||t>=capacity())throw std::logic_error("decode requires initialized cache with free context");
    const std::vector<std::int32_t> ids{token};validate(model_,ids,t);pos_=0;auto& w=*decode_;w.embed(model_,ids,t);
    for(size i=0;i<layers_.size();++i){auto& l=*layers_[i];w.block(model_,i,&l.keys,&l.vals,l.hist.get(),t,true);}
    w.finish(model_,false);pos_=t+1;return w.logits;
}
std::vector<std::int32_t> greedy_generate(InferenceState& state,const std::vector<std::int32_t>& prompt,size count){
    const Matrix* y=&state.prefill(prompt);count=std::min(count,state.capacity()-state.position()+1);
    std::vector<std::int32_t> result;result.reserve(count);
    for(size i=0;i<count;++i){auto v=cuda::download_logits(*y);auto id=static_cast<std::int32_t>(std::max_element(v.begin(),v.end())-v.begin());result.push_back(id);if(i+1<count)y=&state.decode_step(id);}
    return result;
}
}
