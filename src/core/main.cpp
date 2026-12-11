#include "data/config.hpp"
#include <iostream>
int main() {
    const data::Config c;
    std::cout << "DATA 0.1.0 | foundation only\n"
              << "vocab=" << c.vocab_size << " d_model=" << c.d_model
              << " layers=" << c.n_layers << " heads=" << c.n_heads
              << " head_dim=" << c.head_dim() << " context=" << c.context
              << " conv_width=" << c.conv_width << " window=" << c.window << '\n'
              << "theoretical KV bytes (batch=1): " << c.kv_bytes(1) << '\n';
}
