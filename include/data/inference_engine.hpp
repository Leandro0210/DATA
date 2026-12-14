#pragma once
#include "data/request_server.hpp"
#include <filesystem>
namespace data::server {
struct EngineConfig {
    std::filesystem::path weights, merges;
    std::string backend="cpu-seq";
    std::size_t workers=2;
};
// Factory captures configuration only; Server invokes and destroys the engine on its owner thread.
EngineFactory inference_factory(EngineConfig config);
}
