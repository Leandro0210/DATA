#include "data/sampling.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace data::inference::sampling {
Distribution distribution(const float* logits, std::size_t count, Options o) {
    if (!logits || count == 0 || count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("invalid vocabulary");
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) || o.top_p <= 0 || o.top_p > 1 || o.top_k > count)
        throw std::invalid_argument("invalid sampling options");
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(logits[i])) throw std::invalid_argument("nonfinite logit");
    const auto best = static_cast<std::int32_t>(std::max_element(logits, logits + count) - logits);
    if (o.temperature == 0) return {{best, 1.0}};
    std::vector<std::int32_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    const auto higher = [logits](auto a, auto b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; };
    if (o.top_k && o.top_k < count) {
        std::partial_sort(order.begin(), order.begin() + o.top_k, order.end(), higher);
        order.resize(o.top_k);
    } else std::sort(order.begin(), order.end(), higher);
    Distribution result;
    result.reserve(order.size());
    double sum = 0;
    for (const auto id : order) {
        const double w = std::exp((static_cast<double>(logits[id]) - static_cast<double>(logits[best])) / o.temperature);
        if (w > 0) { result.push_back({id, w}); sum += w; }
    }
    if (o.top_p < 1) {
        const double threshold = o.top_p * sum;
        double cumulative = 0;
        std::size_t keep = 0;
        do { cumulative += result[keep++].probability; } while (keep < result.size() && cumulative < threshold);
        result.resize(keep);
        sum = cumulative;
    }
    for (auto& item : result) item.probability /= sum;
    // Very small subnormal weights can round to zero after normalization.
    result.erase(std::remove_if(result.begin(), result.end(), [](const Candidate& c){return c.probability == 0;}), result.end());
    return result;
}
std::int32_t sample_at(const Distribution& d, double u) {
    if (d.empty() || !std::isfinite(u) || u < 0 || u >= 1) throw std::invalid_argument("invalid categorical input");
    double total = 0;
    for (const auto& c : d) {
        if (c.token < 0 || !std::isfinite(c.probability) || c.probability <= 0 || c.probability > 1)
            throw std::invalid_argument("invalid probability");
        total += c.probability;
    }
    if (std::abs(total - 1.0) > 1e-8) throw std::invalid_argument("probabilities not normalized");
    // Scale by actual total to absorb roundoff; intervals are half-open.
    const double target = u * total;
    double cumulative = 0;
    for (const auto& c : d) {
        cumulative += c.probability;
        if (target < cumulative) return c.token;
    }
    return d.back().token;
}
double Sampler::next_uniform() noexcept {
    std::uint64_t z = (state_ += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * 0x1.0p-53;
}
std::int32_t Sampler::sample(const float* logits, std::size_t count, Options o) {
    const auto d = distribution(logits, count, o);
    return o.temperature == 0 ? d.front().token : sample_at(d, next_uniform());
}
}
