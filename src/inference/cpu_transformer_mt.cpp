#include "data/cpu_transformer_mt.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace data::inference::mt {
namespace {
std::size_t product(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b) throw std::overflow_error("cache area");
    return a*b;
}
Matrix last_logits(const Ops& ops,const ModelWeights& m,const Matrix& x) {
    Matrix last(1,x.cols());std::copy_n(x.row(x.rows()-1),x.cols(),last.data());
    auto y=ops.linear(ops.layer_norm(last,m.final_norm_weight(),m.final_norm_bias()),m.token_embedding());
    for(std::size_t j=0;j<y.size();++j) if(!std::isfinite(y.data()[j])) throw std::runtime_error("nonfinite logits");
    return y;
}
Matrix cached_attention(ThreadPool& pool,const Matrix& qkv,const std::vector<float>& keys,const std::vector<float>& values,
                       std::size_t t,std::size_t heads,std::size_t window) {
    const auto d=qkv.cols()/3, hd=d/heads;
    const auto first=window && t>=window?t-window+1:0;
    const auto n=t-first+1;
    const float scale=1.0f/std::sqrt(static_cast<float>(hd));
    Matrix out(1,d);
    pool.parallel_for(heads,[&](auto begin,auto end){
    std::vector<float> scores(n);
    for(std::size_t h=begin;h<end;++h) {
        const float* q=qkv.data()+h*hd;
        for(std::size_t k=first;k<=t;++k) {
            const float* key=keys.data()+k*d+h*hd;
            float dot=0;for(std::size_t j=0;j<hd;++j)dot+=q[j]*key[j];
            scores[k-first]=dot*scale;
        }
        cpu::softmax(scores.data(),n);
        float* y=out.data()+h*hd;
        for(std::size_t k=first;k<=t;++k) {
            const float* v=values.data()+k*d+h*hd;
            for(std::size_t j=0;j<hd;++j)y[j]+=scores[k-first]*v[j];
        }
    }
    });
    return out;
}
}
InferenceState::InferenceState(const ModelWeights& model,ThreadPool& pool): model_(model),pool_(pool),ops_(pool) {
    const auto& c=model_.config();c.validate();
    const auto d=static_cast<std::size_t>(c.d_model), n=static_cast<std::size_t>(c.context);
    const auto h=static_cast<std::size_t>(c.conv_width-1), l=static_cast<std::size_t>(c.n_layers);
    const auto kv=product(n,d), conv=product(h,d);
    // Bound aggregate size before allocation (including conv). No arbitrary per-layer allocations on invalid config.
    const auto cb=product(conv,l);
    const auto kb=product(product(kv,2),l);
    if(cb>std::numeric_limits<std::size_t>::max()-kb || cb+kb>default_max_weight_bytes/sizeof(float))
        throw std::length_error("cache exceeds 2 GiB limit");
    layers_.resize(l);
    for(auto& layer:layers_) {layer.keys.resize(kv);layer.values.resize(kv);layer.conv.resize(conv);}
}
std::size_t InferenceState::cache_bytes() const noexcept {
    std::size_t n=0;for(const auto& l:layers_)n+=l.keys.size()+l.values.size()+l.conv.size();return n*sizeof(float);
}
Matrix InferenceState::prefill(const std::vector<std::int32_t>& tokens) {
    const auto& c=model_.config();const auto d=static_cast<std::size_t>(c.d_model), hist=static_cast<std::size_t>(c.conv_width-1);
    // Validate before mutating; embedding checks token IDs as well.
    auto x=ops_.embedding(tokens,model_.token_embedding(),model_.position_embedding());
    pos_=0; // Any subsequent failure leaves state uninitialized (must prefill again).
    for(std::size_t i=0;i<layers_.size();++i) {
        auto& cache=layers_[i];auto w=[&](LayerTensor t){return model_.layer(i,t);};
        auto project=[&](const Matrix& a,LayerTensor wt,LayerTensor bt){const auto b=w(bt);return ops_.linear(a,w(wt),&b);};
        const auto n=ops_.layer_norm(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias));
        // History right-aligned, zero padded on the left. Stores normalized LN1 inputs.
        std::fill(cache.conv.begin(),cache.conv.end(),0.0f);
        const auto keep=std::min(hist,tokens.size());
        if(keep)std::copy_n(n.row(tokens.size()-keep),keep*d,cache.conv.data()+(hist-keep)*d);
        ops_.add_inplace(x,ops_.causal_conv(n,w(LayerTensor::conv_weight),w(LayerTensor::conv_bias)));
        const auto qkv=project(ops_.layer_norm(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias)),LayerTensor::qkv_weight,LayerTensor::qkv_bias);
        for(std::size_t t=0;t<tokens.size();++t) {
            std::copy_n(qkv.row(t)+d,d,cache.keys.data()+t*d);
            std::copy_n(qkv.row(t)+2*d,d,cache.values.data()+t*d);
        }
        ops_.add_inplace(x,project(ops_.causal_attention(qkv,c.n_heads,c.window),LayerTensor::proj_weight,LayerTensor::proj_bias));
        auto ff=project(ops_.layer_norm(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias)),LayerTensor::fc1_weight,LayerTensor::fc1_bias);
        ops_.gelu_inplace(ff);ops_.add_inplace(x,project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias));
    }
    auto y=last_logits(ops_,model_,x);pos_=tokens.size();return y;
}
Matrix InferenceState::decode_step(std::int32_t token) {
    const auto& c=model_.config();const auto d=static_cast<std::size_t>(c.d_model),hist=static_cast<std::size_t>(c.conv_width-1);
    const auto t=pos_;if(!t || t>=static_cast<std::size_t>(c.context))throw std::logic_error("decode requires initialized cache with free context");
    auto x=ops_.embedding({token},model_.token_embedding(),model_.position_embedding(),t);
    pos_=0; // Fail closed if a computation/allocation fails after cache mutation.
    for(std::size_t i=0;i<layers_.size();++i) {
        auto& cache=layers_[i];auto w=[&](LayerTensor a){return model_.layer(i,a);};
        auto project=[&](const Matrix& a,LayerTensor wt,LayerTensor bt){const auto b=w(bt);return ops_.linear(a,w(wt),&b);};
        const auto n=ops_.layer_norm(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias));
        const auto cw=w(LayerTensor::conv_weight), cb=w(LayerTensor::conv_bias);
        Matrix conv(1,d);
        const auto first=t>=hist?0:hist-t;
        pool_.parallel_for(d,[&](auto begin,auto end){
        for(std::size_t ch=begin;ch<end;++ch) {
            float sum=0;
            for(std::size_t j=first;j<hist;++j)sum+=cw.data[ch*(hist+1)+j]*cache.conv[j*d+ch];
            sum+=cw.data[ch*(hist+1)+hist]*n.data()[ch];
            conv.data()[ch]=sum+cb.data[ch];
        }
        },64);
        if(hist) {
            if(hist>1)std::copy(cache.conv.begin()+d,cache.conv.end(),cache.conv.begin());
            std::copy_n(n.data(),d,cache.conv.data()+(hist-1)*d);
        }
        ops_.add_inplace(x,conv);
        const auto qkv=project(ops_.layer_norm(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias)),LayerTensor::qkv_weight,LayerTensor::qkv_bias);
        std::copy_n(qkv.data()+d,d,cache.keys.data()+t*d);
        std::copy_n(qkv.data()+2*d,d,cache.values.data()+t*d);
        ops_.add_inplace(x,project(cached_attention(pool_,qkv,cache.keys,cache.values,t,c.n_heads,c.window),LayerTensor::proj_weight,LayerTensor::proj_bias));
        auto ff=project(ops_.layer_norm(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias)),LayerTensor::fc1_weight,LayerTensor::fc1_bias);
        ops_.gelu_inplace(ff);ops_.add_inplace(x,project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias));
    }
    auto y=last_logits(ops_,model_,x);pos_=t+1;return y;
}
std::vector<std::int32_t> greedy_generate(InferenceState& state,const std::vector<std::int32_t>& prompt,std::size_t count) {
    auto y=state.prefill(prompt);
    count=std::min(count,state.capacity()-state.position()+1);
    std::vector<std::int32_t> result;result.reserve(count);
    for(std::size_t i=0;i<count;++i) {
        const auto id=static_cast<std::int32_t>(std::max_element(y.data(),y.data()+y.size())-y.data());
        result.push_back(id);
        if(i+1<count)y=state.decode_step(id);
    }
    return result;
}
}

namespace data::inference::mt {
namespace {
Matrix hidden(const Ops& ops,const ModelWeights& model, const std::vector<std::int32_t>& tokens) {
    const auto& cfg=model.config();
    if(tokens.empty() || tokens.size()>static_cast<std::size_t>(cfg.context))
        throw std::invalid_argument("prompt length outside context");
    auto x=ops.embedding(tokens,model.token_embedding(),model.position_embedding());
    for(std::size_t i=0;i<static_cast<std::size_t>(cfg.n_layers);++i) {
        auto w=[&](LayerTensor t){return model.layer(i,t);};
        auto project=[&](const Matrix& a,LayerTensor wt,LayerTensor bt){
            const auto b=w(bt);return ops.linear(a,w(wt),&b);
        };
        {
            const auto n=ops.layer_norm(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias));
            ops.add_inplace(x,ops.causal_conv(n,w(LayerTensor::conv_weight),w(LayerTensor::conv_bias)));
        }
        {
            const auto n=ops.layer_norm(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias));
            const auto qkv=project(n,LayerTensor::qkv_weight,LayerTensor::qkv_bias);
            const auto att=ops.causal_attention(qkv,static_cast<std::size_t>(cfg.n_heads),static_cast<std::size_t>(cfg.window));
            ops.add_inplace(x,project(att,LayerTensor::proj_weight,LayerTensor::proj_bias));
        }
        {
            const auto n=ops.layer_norm(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias));
            auto ff=project(n,LayerTensor::fc1_weight,LayerTensor::fc1_bias);
            ops.gelu_inplace(ff);
            ops.add_inplace(x,project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias));
        }
    }
    return x;
}
Matrix logits(const Ops& ops,const ModelWeights& model,const Matrix& x) {
    auto y=ops.linear(ops.layer_norm(x,model.final_norm_weight(),model.final_norm_bias()),model.token_embedding());
    for(std::size_t i=0;i<y.size();++i)
        if(!std::isfinite(y.data()[i])) throw std::runtime_error("nonfinite logits");
    return y;
}
}
Matrix forward(const ModelWeights& model,ThreadPool& pool,const std::vector<std::int32_t>& tokens) {
    const Ops ops(pool);return logits(ops,model,hidden(ops,model,tokens));
}
Matrix prefill(const ModelWeights& model,ThreadPool& pool,const std::vector<std::int32_t>& tokens) {
    const Ops ops(pool);const auto x=hidden(ops,model,tokens);
    Matrix last(1,x.cols());
    std::copy_n(x.row(x.rows()-1),x.cols(),last.data());
    return logits(ops,model,last);
}
}
