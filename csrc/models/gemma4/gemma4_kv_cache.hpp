#pragma once
#include "gemma4_weights.hpp"
namespace gemma4 {
struct LayerKV {
    std::shared_ptr<DeviceBuffer> k, v;
    int32_t *positions = nullptr;
    int slots = 0, updated_until = 0;
};
struct KVRead {
    gemma4_bf16 *k, *v;
    int32_t *positions;
    int first, count, slots;
    bool ring;
};
class Gemma4KVCache {
public:
    Gemma4Config config;
    std::shared_ptr<MemoryPool> memory_pool;
    int max_cache_len, current_seq_len_ = 0;
    bool linear_reference;
    gemma4Stream_t stream;
    std::vector<LayerKV> layers;
    std::map<int, LayerKV> prefill_transient_kv_;
    std::shared_ptr<DeviceBuffer> position_arena;
    size_t peak_transient_bytes = 0, allocation_count = 0;
    explicit Gemma4KVCache(const Gemma4Config &, int, gemma4Stream_t, bool = false, std::shared_ptr<MemoryPool> = nullptr);
    ~Gemma4KVCache();
    void release_storage();
    void reserve_prefill_storage(int);
    void begin_step(int, int);
    void write(int, const gemma4_bf16 *, const gemma4_bf16 *, int, int);
    KVRead get_layer_kv(int, int, int) const;
    void finish_step(int);
    void clear_prefill_transient();
    void reset_cursor_only();
    nlohmann::json audit() const;
};
} // namespace gemma4
