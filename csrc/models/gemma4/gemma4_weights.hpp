#pragma once
#include "gemma4_config.hpp"
#include "kernels/gemma4_maca_compat.h"
#include <map>
#include <memory>
#include <vector>
namespace gemma4 {
void runtime_check(gemma4Error_t, const char *);
struct DeviceBuffer {
    void *data = nullptr;
    size_t bytes = 0;
    explicit DeviceBuffer(size_t);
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
    explicit Gemma4Weights(const Gemma4Config &);
    std::map<std::string, std::vector<int64_t>> expected;
    std::map<std::string, WeightEntry> entries;
    void allocate_weight_on_device(const std::string &, const std::vector<int64_t> &);
    void copy_weight_slice_h2d(const std::string &, uintptr_t, size_t, size_t);
    void assert_all_resident_on_metax0() const;
    gemma4_bf16 *get(const std::string &) const;
    nlohmann::json audit() const;
};
} // namespace gemma4
