#pragma once
#include "gemma4_weights.hpp"
#include <mutex>
namespace gemma4 {
class Gemma4AudioEncoder {
    Gemma4Config config_;
    std::shared_ptr<MemoryPool> pool_;
    std::shared_ptr<DeviceBuffer> frequencies_;
    void *blas_ = nullptr;
    mutable std::mutex mutex_;
    size_t calls_ = 0;
    void linear(const gemma4_bf16 *, gemma4_bf16 *, gemma4_bf16 *, const std::string &, int, int, int, bool, gemma4Stream_t, const gemma4_bf16 * = nullptr);

public:
    Gemma4Weights weights;
    explicit Gemma4AudioEncoder(const std::string &);
    ~Gemma4AudioEncoder();
    void encode(const float *, gemma4_bf16 *, int, int, gemma4Stream_t, gemma4_bf16 * = nullptr);
    size_t encode_call_count(bool reset = false);
    nlohmann::json audit() const;
    nlohmann::json trim_memory();
};
} // namespace gemma4
