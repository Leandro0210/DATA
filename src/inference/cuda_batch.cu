#include "data/cuda_batch.hpp"
#include "data/cuda_linear_opt.hpp"
#include "data/cuda_norm_attention_opt.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace data::inference::cuda::opt {
namespace {
using S=std::size_t;
constexpr unsigned nt=128;
struct Item {int slot,pos,token;};
S mul(S a,S b){if(b&&a>std::numeric_limits<S>::max()/b)throw std::overflow_error("batch extent");return a*b;}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void launch(){check(cudaGetLastError());}
unsigned grid(S n){return static_cast<unsigned>(std::min<S>(65535,(n+255)/256));}
__device__ S start(){return S(blockIdx.x)*blockDim.x+threadIdx.x;}
__device__ S stride(){return S(gridDim.x)*blockDim.x;}
__global__ void embed(const Item* meta,const float* tw,const float* pw,float* x,S n,S d){
 for(S i=start();i<n*d;i+=stride()){auto m=meta[i/d];x[i]=tw[S(m.token)*d+i%d]+pw[S(m.pos)*d+i%d];}
}
__global__ void conv_prompt(const float* n,const float* w,const float* b,float* x,float* hist,S rows,S d,S h,S slot){
 for(S i=start();i<rows*d;i+=stride()){S r=i/d,c=i%d,first=r>=h?0:h-r;float sum=0;
  for(S j=first;j<=h;++j)sum+=w[c*(h+1)+j]*n[(r-(h-j))*d+c];x[i]+=sum+b[c];}
 for(S i=start();i<h*d;i+=stride()){S r=i/d,c=i%d;hist[(slot*h+r)*d+c]=h-r>rows?0.0f:n[(rows-(h-r))*d+c];}
}
__global__ void conv_batch(const Item* meta,const float* n,const float* w,const float* b,float* x,float* hist,S rows,S d,S h){
 for(S i=start();i<rows*d;i+=stride()){S r=i/d,c=i%d,t=meta[r].pos,slot=meta[r].slot,first=t>=h?0:h-t;float sum=0;
  for(S j=first;j<h;++j)sum+=w[c*(h+1)+j]*hist[(slot*h+j)*d+c];
  sum+=w[c*(h+1)+h]*n[i];x[i]+=sum+b[c];
  for(S j=1;j<h;++j)hist[(slot*h+j-1)*d+c]=hist[(slot*h+j)*d+c];if(h)hist[(slot*h+h-1)*d+c]=n[i];}
}
__global__ void store(const Item* meta,const float* qkv,float* k,float* v,S rows,S d,S cap){
 for(S i=start();i<rows*d;i+=stride()){S r=i/d,c=i%d;auto m=meta[r];S dst=(S(m.slot)*cap+S(m.pos))*d+c;k[dst]=qkv[r*3*d+d+c];v[dst]=qkv[r*3*d+2*d+c];}
}
template<bool Max> __device__ float reduce(float v,float* s){unsigned lane=threadIdx.x;s[lane]=v;__syncthreads();for(unsigned step=nt/2;step;step/=2){if(lane<step)s[lane]=Max?fmaxf(s[lane],s[lane+step]):s[lane]+s[lane+step];__syncthreads();}float result=s[0];__syncthreads();return result;}
__global__ void attend(const Item* meta,const float* qkv,const float* keys,const float* vals,float* y,S rows,S d,S heads,S cap,S window,float scale){
 extern __shared__ float storage[];volatile float* scores=storage;__shared__ float s[nt];S hd=d/heads;
 for(S task=blockIdx.x;task<rows*heads;task+=gridDim.x){S r=task/heads,off=(task%heads)*hd,t=meta[r].pos,slot=meta[r].slot;
  S first=window&&t>=window?t-window+1:0,count=t-first+1,base=slot*cap*d;const float* q=qkv+r*3*d+off;float m=-CUDART_INF_F;
  for(S j=count+threadIdx.x;j<(count+3)/4*4;j+=nt)scores[j]=0.0f;
  #pragma unroll 1
  for(S j=threadIdx.x;j<count;j+=nt){const float* k=keys+base+(first+j)*d+off;float dot=0;for(S c=0;c<hd;++c)dot+=q[c]*k[c];float z=dot*scale;scores[j]=z;m=fmaxf(m,z);}
  m=reduce<true>(m,s);float sum=0;
  #pragma unroll 1
  for(S j=threadIdx.x;j<count;j+=nt){float z=expf(scores[j]-m);scores[j]=z;sum+=z;}
  sum=reduce<false>(sum,s);
  #pragma unroll 1
  for(S j=threadIdx.x;j<count;j+=nt)scores[j]/=sum;
  __syncthreads();for(S c=threadIdx.x;c<hd;c+=nt){float z=0;
   #pragma unroll 1
   for(S j=0;j<count;++j)z+=scores[j]*vals[base+(first+j)*d+off+c];y[r*d+off+c]=z;}
  __syncthreads();}
}
struct Meta {Item* ptr=nullptr;explicit Meta(S n){check(cudaMalloc(reinterpret_cast<void**>(&ptr),mul(n,sizeof(Item))));}~Meta(){if(ptr)(void)cudaFree(ptr);}Meta(const Meta&)=delete;Meta& operator=(const Meta&)=delete;};
struct Layer {Buffer k,v;std::unique_ptr<Buffer> h;Layer(S kv,S hist):k(kv),v(kv),h(hist?std::make_unique<Buffer>(hist):nullptr){}};
struct Work {Meta meta;Matrix x,n,qkv,a,tmp,ff,logits,last,lastnorm;
 Work(const Config& c,S rows,bool prompt):meta(rows),x(rows,c.d_model),n(rows,c.d_model),qkv(rows,3ULL*c.d_model),a(rows,c.d_model),tmp(rows,c.d_model),ff(rows,4ULL*c.d_model),logits(prompt?1:rows,c.vocab_size),last(1,c.d_model),lastnorm(1,c.d_model){}
};
class Batch final:public server::BatchBackend {
 const DeviceWeights& m_;S slots_,bytes_;std::vector<S> pos_;std::vector<std::unique_ptr<Layer>> layers_;std::vector<std::unique_ptr<Work>> work_;std::unique_ptr<Work> prompt_;
 void validate_token(int t)const{if(t<0||S(t)>=vocab())throw std::out_of_range("token");}
 std::vector<std::vector<float>> run(Work& w,const std::vector<Item>& items,bool prompt){
  const auto& c=m_.config();S r=items.size(),d=c.d_model,h=c.conv_width-1;
  check(cudaMemcpy(w.meta.ptr,items.data(),items.size()*sizeof(Item),cudaMemcpyHostToDevice));
  embed<<<grid(r*d),256>>>(w.meta.ptr,m_.token_embedding().data,m_.position_embedding().data,w.x.data(),r,d);launch();
  for(S i=0;i<layers_.size();++i){auto& l=*layers_[i];auto wt=[&](LayerTensor t){return m_.layer(i,t);};
   auto proj=[&](const Matrix& x,LayerTensor a,LayerTensor b,Matrix& y){auto bias=wt(b);linear_into(x,wt(a),&bias,y);};
   layer_norm_into(w.x,wt(LayerTensor::ln1_weight),wt(LayerTensor::ln1_bias),w.n);
   if(prompt)conv_prompt<<<grid(r*d),256>>>(w.n.data(),wt(LayerTensor::conv_weight).data,wt(LayerTensor::conv_bias).data,w.x.data(),l.h?l.h->data():nullptr,r,d,h,items[0].slot);
   else conv_batch<<<grid(r*d),256>>>(w.meta.ptr,w.n.data(),wt(LayerTensor::conv_weight).data,wt(LayerTensor::conv_bias).data,w.x.data(),l.h?l.h->data():nullptr,r,d,h);
   launch();layer_norm_into(w.x,wt(LayerTensor::ln2_weight),wt(LayerTensor::ln2_bias),w.n);proj(w.n,LayerTensor::qkv_weight,LayerTensor::qkv_bias,w.qkv);
   store<<<grid(r*d),256>>>(w.meta.ptr,w.qkv.data(),l.k.data(),l.v.data(),r,d,context());launch();
   if(prompt)causal_attention_into(w.qkv,c.n_heads,c.window,w.a);
   else {S visible=c.window?std::min<S>(context(),c.window):context();attend<<<static_cast<unsigned>(std::min<S>(65535,r*c.n_heads)),nt,((visible+3)/4*4)*sizeof(float)>>>(w.meta.ptr,w.qkv.data(),l.k.data(),l.v.data(),w.a.data(),r,d,c.n_heads,context(),c.window,1.0f/std::sqrt(float(d/c.n_heads)));launch();}
   proj(w.a,LayerTensor::proj_weight,LayerTensor::proj_bias,w.tmp);add_inplace(w.x,w.tmp);
   layer_norm_into(w.x,wt(LayerTensor::ln3_weight),wt(LayerTensor::ln3_bias),w.n);proj(w.n,LayerTensor::fc1_weight,LayerTensor::fc1_bias,w.ff);gelu_inplace(w.ff);proj(w.ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias,w.tmp);add_inplace(w.x,w.tmp);
  }
  if(prompt){check(cudaMemcpyAsync(w.last.data(),w.x.data()+(r-1)*d,d*sizeof(float),cudaMemcpyDeviceToDevice));layer_norm_into(w.last,m_.final_norm_weight(),m_.final_norm_bias(),w.lastnorm);linear_into(w.lastnorm,m_.token_embedding(),nullptr,w.logits);}
  else {layer_norm_into(w.x,m_.final_norm_weight(),m_.final_norm_bias(),w.n);linear_into(w.n,m_.token_embedding(),nullptr,w.logits);}
  synchronize();std::vector<float> flat(w.logits.size());w.logits.download(flat.data(),flat.size());std::vector<std::vector<float>> result;for(S i=0;i<w.logits.rows();++i)result.emplace_back(flat.begin()+i*vocab(),flat.begin()+(i+1)*vocab());return result;
 }
public:
 Batch(const DeviceWeights& m,S slots):m_(m),slots_(slots),bytes_(0){const auto& c=m.config();c.validate();if(!slots||slots>16||(c.window?std::min(c.window,c.context):c.context)>4096)throw std::invalid_argument("batch slots/visible context");S kv=mul(mul(slots,c.context),c.d_model),h=mul(mul(slots,c.conv_width-1),c.d_model);if(kv>(std::numeric_limits<S>::max()-h)/2)throw std::overflow_error("batch cache extent");bytes_=mul(mul(2*kv+h,c.n_layers),sizeof(float));if(bytes_>default_max_weight_bytes)throw std::length_error("batch cache limit");pos_.resize(slots);work_.resize(slots+1);for(int i=0;i<c.n_layers;++i)layers_.push_back(std::make_unique<Layer>(kv,h));}
 S context()const noexcept override{return m_.config().context;} S vocab()const noexcept override{return m_.config().vocab_size;} S cache_bytes()const noexcept override{return bytes_;}
 void reset(S slot)noexcept override{if(slot<slots_)pos_[slot]=0;}
 std::vector<float> prefill(S slot,const generation::IDs& ids) override{if(slot>=slots_||pos_[slot]||ids.empty()||ids.size()>context())throw std::invalid_argument("prefill slot/length");std::vector<Item> items;for(S i=0;i<ids.size();++i){validate_token(ids[i]);items.push_back({int(slot),int(i),ids[i]});}if(!prompt_||prompt_->x.rows()!=ids.size())prompt_=std::make_unique<Work>(m_.config(),ids.size(),true);auto result=run(*prompt_,items,true);pos_[slot]=ids.size();return std::move(result[0]);}
 std::vector<std::vector<float>> decode(const std::vector<server::DecodeItem>& ids)override{if(ids.empty()||ids.size()>slots_)throw std::invalid_argument("batch size");std::vector<Item> items;std::vector<bool> seen(slots_);for(auto a:ids){if(a.slot>=slots_||seen[a.slot]||!pos_[a.slot]||pos_[a.slot]>=context())throw std::invalid_argument("decode slot/position");validate_token(a.token);seen[a.slot]=true;items.push_back({int(a.slot),int(pos_[a.slot]),a.token});}auto& w=work_[ids.size()];if(!w)w=std::make_unique<Work>(m_.config(),ids.size(),false);for(auto a:ids)pos_[a.slot]=0;auto result=run(*w,items,false);for(auto a:items)pos_[a.slot]=S(a.pos)+1;return result;}
};
}
std::unique_ptr<server::BatchBackend> make_cuda_batch(const DeviceWeights& m,std::size_t slots){return std::make_unique<Batch>(m,slots);}
}
