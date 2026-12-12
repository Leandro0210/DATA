#include "data/cuda_transformer.hpp"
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
        sum+=w[c*(h+1)+h]*x[c];y[c]=sum+b[c];
        for(size j=1;j<h;++j)hist[(j-1)*d+c]=hist[j*d+c];
        if(h)hist[(h-1)*d+c]=x[c];
    }
}
__global__ void cached_scores(const float* qkv,const float* keys,float* scores,size d,size hd,size n,size first,size count,float scale){
    for(size i=start();i<count;i+=stride()){
        const size h=i/n,k=first+i%n;float sum=0;
        for(size j=0;j<hd;++j)sum+=qkv[h*hd+j]*keys[k*d+h*hd+j];
        scores[i]=sum*scale;
    }
}
__global__ void cached_values(const float* vals,const float* probs,float* y,size d,size hd,size n,size first){
    for(size c=start();c<d;c+=stride()){
        float sum=0;const size h=c/hd;
        for(size j=0;j<n;++j)sum+=probs[h*n+j]*vals[(first+j)*d+c];
        y[c]=sum;
    }
}
Matrix cached_attention(const Matrix& qkv,const Buffer& keys,const Buffer& vals,size t,size heads,size window){
    const size d=qkv.cols()/3,hd=d/heads,first=window&&t>=window?t-window+1:0,n=t-first+1;
    Matrix scores(heads,n),y(1,d);
    cached_scores<<<blocks(scores.size()),threads>>>(qkv.data(),keys.data(),scores.data(),d,hd,n,first,scores.size(),1.0f/std::sqrt(static_cast<float>(hd)));launched();
    softmax_rows_inplace(scores);
    cached_values<<<blocks(d),threads>>>(vals.data(),scores.data(),y.data(),d,hd,n,first);launched();
    synchronize();return y;
}
void validate(const DeviceWeights& m,const std::vector<std::int32_t>& ids,size pos=0){
    const auto& c=m.config();const size cap=c.context;
    if(ids.empty()||pos>cap||ids.size()>cap-pos)throw std::invalid_argument("prompt outside context");
    for(auto id:ids)if(id<0||id>=c.vocab_size)throw std::out_of_range("token ID");
}
Matrix logits(const DeviceWeights& m,const Matrix& x,bool last){
    if(!last||x.rows()==1){auto y=linear(layer_norm(x,m.final_norm_weight(),m.final_norm_bias()),m.token_embedding());synchronize();return y;}
    Matrix row(1,x.cols());check(cudaMemcpy(row.data(),x.data()+(x.rows()-1)*x.cols(),row.size()*sizeof(float),cudaMemcpyDeviceToDevice),"last row copy");
    auto y=linear(layer_norm(row,m.final_norm_weight(),m.final_norm_bias()),m.token_embedding());synchronize();return y;
}
// The same block path is used for stateless forward and cache prefill.
// Cache pointers are optional, owned by the caller; no host activations.
void block(const DeviceWeights& m,Matrix& x,size i,Buffer* keys=nullptr,Buffer* vals=nullptr,Buffer* hist=nullptr){
    const auto& c=m.config();const size d=c.d_model,h=c.conv_width-1;
    auto w=[&](LayerTensor t){return m.layer(i,t);};
    auto project=[&](const Matrix& a,LayerTensor wt,LayerTensor bt){const auto b=w(bt);return linear(a,w(wt),&b);};
    {
        auto n=layer_norm(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias));
        if(hist){history_kernel<<<blocks(h*d),threads>>>(n.data(),hist->data(),n.rows(),d,h);launched();}
        add_inplace(x,causal_conv(n,w(LayerTensor::conv_weight),w(LayerTensor::conv_bias)));
    }
    {
        auto qkv=project(layer_norm(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias)),LayerTensor::qkv_weight,LayerTensor::qkv_bias);
        if(keys){store_kv<<<blocks(x.size()),threads>>>(qkv.data(),keys->data(),vals->data(),x.rows(),d,0);launched();}
        add_inplace(x,project(causal_attention(qkv,c.n_heads,c.window),LayerTensor::proj_weight,LayerTensor::proj_bias));
    }
    auto ff=project(layer_norm(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias)),LayerTensor::fc1_weight,LayerTensor::fc1_bias);
    gelu_inplace(ff);add_inplace(x,project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias));
}
Matrix hidden(const DeviceWeights& m,const std::vector<std::int32_t>& ids){
    validate(m,ids);auto x=embedding(ids,m.token_embedding(),m.position_embedding());
    for(size i=0;i<static_cast<size>(m.config().n_layers);++i)block(m,x,i);
    return x;
}
}
struct InferenceState::Layer {
    Buffer keys,vals;std::unique_ptr<Buffer> hist;
    Layer(size kv,size conv):keys(kv),vals(kv),hist(conv?std::make_unique<Buffer>(conv):nullptr){}
};
InferenceState::InferenceState(const DeviceWeights& m):model_(m){
    const auto& c=m.config();c.validate();const size d=c.d_model,n=c.context,h=c.conv_width-1,l=c.n_layers;
    const size kv=product(n,d),conv=product(h,d),kb=product(product(kv,2),l),cb=product(conv,l);
    if(cb>std::numeric_limits<size>::max()-kb||cb+kb>default_max_weight_bytes/sizeof(float))throw std::length_error("cache exceeds 2 GiB limit");
    layers_.reserve(l);for(size i=0;i<l;++i)layers_.push_back(std::make_unique<Layer>(kv,conv));
}
InferenceState::~InferenceState()=default;
size InferenceState::capacity() const noexcept{return model_.config().context;}
size InferenceState::cache_bytes() const noexcept{size n=0;for(const auto& l:layers_)n+=l->keys.size()+l->vals.size()+(l->hist?l->hist->size():0);return n*sizeof(float);}
Matrix forward(const DeviceWeights& m,const std::vector<std::int32_t>& ids){return logits(m,hidden(m,ids),false);}
Matrix prefill(const DeviceWeights& m,const std::vector<std::int32_t>& ids){return logits(m,hidden(m,ids),true);}
Matrix InferenceState::prefill(const std::vector<std::int32_t>& ids){
    validate(model_,ids);auto x=embedding(ids,model_.token_embedding(),model_.position_embedding());pos_=0;
    for(size i=0;i<layers_.size();++i){auto& l=*layers_[i];block(model_,x,i,&l.keys,&l.vals,l.hist.get());}
    auto y=logits(model_,x,true);pos_=ids.size();return y;
}
Matrix InferenceState::decode_step(std::int32_t token){
    const auto& c=model_.config();const size t=pos_,d=c.d_model,h=c.conv_width-1;
    if(!t||t>=capacity())throw std::logic_error("decode requires initialized cache with free context");
    validate(model_,{token},t);auto x=embedding({token},model_.token_embedding(),model_.position_embedding(),t);pos_=0;
    for(size i=0;i<layers_.size();++i){
        auto& l=*layers_[i];auto w=[&](LayerTensor a){return model_.layer(i,a);};
        auto project=[&](const Matrix& a,LayerTensor wt,LayerTensor bt){const auto b=w(bt);return linear(a,w(wt),&b);};
        {
            auto n=layer_norm(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias));Matrix cv(1,d);
            conv_step_kernel<<<blocks(d),threads>>>(n.data(),l.hist?l.hist->data():nullptr,w(LayerTensor::conv_weight).data,w(LayerTensor::conv_bias).data,cv.data(),d,h,t);launched();
            add_inplace(x,cv);
        }
        {
            auto qkv=project(layer_norm(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias)),LayerTensor::qkv_weight,LayerTensor::qkv_bias);
            store_kv<<<blocks(d),threads>>>(qkv.data(),l.keys.data(),l.vals.data(),1,d,t);launched();
            add_inplace(x,project(cached_attention(qkv,l.keys,l.vals,t,c.n_heads,c.window),LayerTensor::proj_weight,LayerTensor::proj_bias));
        }
        auto ff=project(layer_norm(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias)),LayerTensor::fc1_weight,LayerTensor::fc1_bias);
        gelu_inplace(ff);add_inplace(x,project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias));
    }
    auto y=logits(model_,x,true);pos_=t+1;return y;
}
std::vector<float> download_logits(const Matrix& y){std::vector<float> v(y.size());y.download(v.data(),v.size());for(float f:v)if(!std::isfinite(f))throw std::runtime_error("nonfinite logits");return v;}
std::vector<std::int32_t> greedy_generate(InferenceState& state,const std::vector<std::int32_t>& prompt,size count){
    auto y=state.prefill(prompt);count=std::min(count,state.capacity()-state.position()+1);
    std::vector<std::int32_t> result;result.reserve(count);
    for(size i=0;i<count;++i){auto v=download_logits(y);auto id=static_cast<std::int32_t>(std::max_element(v.begin(),v.end())-v.begin());result.push_back(id);if(i+1<count)y=state.decode_step(id);}
    return result;
}
}
