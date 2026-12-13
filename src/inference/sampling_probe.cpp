#include "data/sampling.hpp"
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace s = data::inference::sampling;
static std::uint64_t integer(const char* str) {
    std::string v(str); std::uint64_t x = 0;
    auto r = std::from_chars(v.data(), v.data()+v.size(), x);
    if (r.ec != std::errc{} || r.ptr != v.data()+v.size()) throw std::invalid_argument("invalid integer");
    return x;
}
static double real(const char* str) {
    std::string v(str); std::size_t end = 0; const auto x = std::stod(v,&end);
    if (end != v.size() || !std::isfinite(x)) throw std::invalid_argument("invalid real");
    return x;
}
int main(int argc, char** argv) {
    try {
        if (argc != 6) throw std::invalid_argument("usage: data_sampling_probe TEMPERATURE K P SEED COUNT < logits.txt");
        auto k = integer(argv[2]), count = integer(argv[5]);
        if (k > 1000000 || count > 1000000) throw std::invalid_argument("probe limit");
        s::Options o{real(argv[1]), static_cast<std::size_t>(k), real(argv[3])};
        s::Sampler sampler(integer(argv[4]));
        std::vector<float> logits; std::string token;
        while (std::cin >> token) {
            if (logits.size() >= 1000000) throw std::invalid_argument("probe vocabulary limit");
            const double value = real(token.c_str());
            if (std::abs(value) > std::numeric_limits<float>::max()) throw std::invalid_argument("logit outside FP32");
            logits.push_back(static_cast<float>(value));
        }
        if (!std::cin.eof() || std::cin.bad()) throw std::invalid_argument("invalid logits input");
        auto d = s::distribution(logits.data(), logits.size(), o);
        std::cout << std::setprecision(17) << "{\"candidates\":[";
        for (std::size_t i=0;i<d.size();++i) { if(i) std::cout << ','; std::cout << '[' << d[i].token << ',' << d[i].probability << ']'; }
        std::cout << "],\"samples\":[";
        for (std::uint64_t i=0;i<count;++i) { if(i) std::cout << ','; std::cout << (o.temperature==0? d.front().token : s::sample_at(d,sampler.next_uniform())); }
        std::cout << "]}\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
