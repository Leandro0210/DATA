#include "data/config.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#define EXPECT(x) do { if(!(x)) { std::cerr << "FAIL: " #x << '\n'; return 1; } } while(false)
template<class Exception, class F> bool throws(F f) { try { f(); } catch(const Exception&) { return true; } return false; }
int main() {
    data::Config c; c.validate();
    EXPECT(c.head_dim()==64);
    EXPECT(c.kv_bytes(1)==3145728ULL);
    EXPECT(c.kv_bytes(16)==50331648ULL);
    EXPECT(c.kv_bytes(0)==0);
    EXPECT(throws<std::overflow_error>([&]{ c.kv_bytes(std::numeric_limits<std::uint64_t>::max()); }));
    auto bad=c; bad.n_heads=3;
    EXPECT(throws<std::invalid_argument>([&]{ bad.validate(); }));
    bad=c; bad.context=0;
    EXPECT(throws<std::invalid_argument>([&]{ bad.validate(); }));
    bad=c; bad.window=-1;
    EXPECT(throws<std::invalid_argument>([&]{ bad.validate(); }));
    auto scale=c; scale.d_model=1024; scale.n_layers=12; scale.n_heads=16; scale.context=2048;
    EXPECT(scale.kv_bytes(16)==3221225472ULL);
    std::cout << "PASS: configuration and theoretical KV size\n";
}
