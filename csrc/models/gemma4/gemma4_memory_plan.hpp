#pragma once
#include "gemma4_config.hpp"
#include <map>
namespace gemma4 {
struct MemoryPlan {
    std::map<std::string, size_t> work_bytes;
    size_t kv_bytes = 0, rope_bytes = 0, attention_bytes = 0, transient_bytes = 0;
    size_t activation_bytes = 0, safety_bytes = 64*1024*1024;
    size_t total_bytes() const;
    nlohmann::json json() const;
};
MemoryPlan make_memory_plan(const Gemma4Config &, int capacity, bool linear_reference = false);
} // namespace gemma4
