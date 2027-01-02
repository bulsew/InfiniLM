#pragma once
#include "gemma4_weights.hpp"
namespace gemma4 {
constexpr int kQueryChunkSize = 512;
class Gemma4EagerAttention {
    std::shared_ptr<MemoryPool> memory_pool_;
    std::shared_ptr<DeviceBuffer> scores_;
    void *blas_ = nullptr;
    size_t peak_bytes_ = 0;
public:
    explicit Gemma4EagerAttention(std::shared_ptr<MemoryPool> = nullptr);
    void release_workspace();
    void reserve_workspace(size_t, gemma4Stream_t);
    void *reserve_auxiliary_workspace(size_t, size_t, gemma4Stream_t);
    ~Gemma4EagerAttention();
    Gemma4EagerAttention(const Gemma4EagerAttention &) = delete;
    Gemma4EagerAttention &operator=(const Gemma4EagerAttention &) = delete;
    void run(const gemma4_bf16 *q, const gemma4_bf16 *k, const gemma4_bf16 *v,
             gemma4_bf16 *out, int T, int S, int Q, int K, int D,
             int q_start_pos, int kv_start_pos, int window, float scale,
             gemma4Stream_t stream, const int32_t *slot_positions = nullptr,
             const int32_t *d_img_group_ids = nullptr, bool unchunked = false);
    nlohmann::json audit() const;
};
} // namespace gemma4
