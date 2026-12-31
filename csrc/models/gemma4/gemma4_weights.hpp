#pragma once
#include "gemma4_config.hpp"
#include "runtime/reusable_memory_pool.hpp"
#include "kernels/gemma4_maca_compat.h"
#include <map>
#include <memory>
#include <vector>
namespace gemma4 {
void runtime_check(gemma4Error_t, const char *);
using MemoryPool = infinilm::runtime::ReusableMemoryPool;
std::shared_ptr<MemoryPool> make_memory_pool();
nlohmann::json pool_stats_json(const MemoryPool::Stats &);
struct DeviceBuffer {
    void *data = nullptr;
    size_t bytes = 0;
    std::shared_ptr<MemoryPool> pool;
    explicit DeviceBuffer(size_t, std::shared_ptr<MemoryPool> = nullptr);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    gemma4_bf16 *bf() const { return static_cast<gemma4_bf16 *>(data); }
};
struct WeightEntry {
    std::shared_ptr<DeviceBuffer> storage;
    std::vector<int64_t> shape;
    size_t copied = 0;
};
class Gemma4Weights {
public:
    explicit Gemma4Weights(const Gemma4Config &, bool vision_only = false, bool audio_only = false);
    std::map<std::string, std::vector<int64_t>> expected;
    std::map<std::string, WeightEntry> entries;
    void allocate_weight_on_device(const std::string &, const std::vector<int64_t> &);
    void copy_weight_slice_h2d(const std::string &, uintptr_t, size_t, size_t);
    void assert_all_resident_on_metax0() const;
    gemma4_bf16 *get(const std::string &) const;
    nlohmann::json audit() const;
};
} // namespace gemma4
