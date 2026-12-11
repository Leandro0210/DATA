#pragma once
#include <cstdint>
namespace data {
struct Config {
    std::int32_t vocab_size=1024, d_model=256, n_layers=6, n_heads=4,
                 context=256, conv_width=4, window=0;
    void validate() const;
    std::int32_t head_dim() const;
    std::uint64_t kv_bytes(std::uint64_t batch) const;
};
}
