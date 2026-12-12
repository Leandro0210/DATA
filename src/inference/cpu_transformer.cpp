#include "data/cpu_transformer.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace data::inference::cpu {
namespace {
Matrix hidden(const ModelWeights& model, const std::vector<std::int32_t>& tokens) {
    const auto& cfg=model.config();
    if(tokens.empty() || tokens.size()>static_cast<std::size_t>(cfg.context))
        throw std::invalid_argument("prompt length outside context");
    auto x=embedding(tokens,model.token_embedding(),model.position_embedding());
    for(std::size_t i=0;i<static_cast<std::size_t>(cfg.n_layers);++i) {
        auto w=[&](LayerTensor t){return model.layer(i,t);};
        auto project=[&](const Matrix& a,LayerTensor wt,LayerTensor bt){
            const auto b=w(bt);return linear(a,w(wt),&b);
        };
        {
            const auto n=layer_norm(x,w(LayerTensor::ln1_weight),w(LayerTensor::ln1_bias));
            add_inplace(x,causal_conv(n,w(LayerTensor::conv_weight),w(LayerTensor::conv_bias)));
        }
        {
            const auto n=layer_norm(x,w(LayerTensor::ln2_weight),w(LayerTensor::ln2_bias));
            const auto qkv=project(n,LayerTensor::qkv_weight,LayerTensor::qkv_bias);
            const auto att=causal_attention(qkv,static_cast<std::size_t>(cfg.n_heads),static_cast<std::size_t>(cfg.window));
            add_inplace(x,project(att,LayerTensor::proj_weight,LayerTensor::proj_bias));
        }
        {
            const auto n=layer_norm(x,w(LayerTensor::ln3_weight),w(LayerTensor::ln3_bias));
            auto ff=project(n,LayerTensor::fc1_weight,LayerTensor::fc1_bias);
            gelu_inplace(ff);
            add_inplace(x,project(ff,LayerTensor::fc2_weight,LayerTensor::fc2_bias));
        }
    }
    return x;
}
Matrix logits(const ModelWeights& model,const Matrix& x) {
    auto y=linear(layer_norm(x,model.final_norm_weight(),model.final_norm_bias()),model.token_embedding());
    for(std::size_t i=0;i<y.size();++i)
        if(!std::isfinite(y.data()[i])) throw std::runtime_error("nonfinite logits");
    return y;
}
}
Matrix forward(const ModelWeights& model,const std::vector<std::int32_t>& tokens) {
    return logits(model,hidden(model,tokens));
}
Matrix prefill(const ModelWeights& model,const std::vector<std::int32_t>& tokens) {
    const auto x=hidden(model,tokens);
    Matrix last(1,x.cols());
    std::copy_n(x.row(x.rows()-1),x.cols(),last.data());
    return logits(model,last);
}
}
