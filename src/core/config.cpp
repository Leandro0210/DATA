#include "data/config.hpp"
#include <limits>
#include <initializer_list>
#include <stdexcept>
namespace data {
void Config::validate() const {
    if(vocab_size<=0 || d_model<=0 || n_layers<=0 || n_heads<=0 || context<=0 || conv_width<=0)
        throw std::invalid_argument("model dimensions must be positive");
    if(d_model % n_heads != 0) throw std::invalid_argument("d_model must be divisible by n_heads");
    if(window<0) throw std::invalid_argument("window must be nonnegative");
}
std::int32_t Config::head_dim() const { validate(); return d_model/n_heads; }
std::uint64_t Config::kv_bytes(std::uint64_t batch) const {
    validate();
    if(batch==0) return 0;
    std::uint64_t size=8;
    for(auto factor : {static_cast<std::uint64_t>(n_layers), batch,
                       static_cast<std::uint64_t>(context), static_cast<std::uint64_t>(d_model)}) {
        if(size>std::numeric_limits<std::uint64_t>::max()/factor)
            throw std::overflow_error("KV cache byte count overflow");
        size*=factor;
    }
    return size;
}
}
