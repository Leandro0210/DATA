#pragma once
#include "data/generation.hpp"
#include <memory>
#include <filesystem>
namespace data::server {
struct DecodeItem {std::size_t slot; std::int32_t token;};
// One owner thread; each row corresponds to the same item index in the input.
class BatchBackend {
public:
    virtual ~BatchBackend()=default;
    virtual std::size_t context()const noexcept=0;
    virtual std::size_t vocab()const noexcept=0;
    virtual std::size_t cache_bytes()const noexcept=0;
    virtual std::vector<float> prefill(std::size_t slot,const inference::generation::IDs& ids)=0;
    virtual std::vector<std::vector<float>> decode(const std::vector<DecodeItem>& items)=0;
    virtual void reset(std::size_t slot)noexcept=0;
};
std::unique_ptr<BatchBackend> make_batch_backend(const std::filesystem::path& weights,const std::string& backend,std::size_t slots);
}
