#ifdef GEMMA4_WITH_METAX
#include "gemma4_kv_cache.hpp"
#include "kernels/gemma4_cache_kernels.h"
#include <algorithm>
#include <limits>
namespace gemma4 {
namespace {
size_t kv_bytes(int slots, int heads, int dim) {
    if (slots <= 0 || heads <= 0 || dim <= 0 || size_t(slots) > std::numeric_limits<size_t>::max() / heads / dim / 2) {
        throw std::runtime_error("invalid KV allocation dimensions");
    }
    return size_t(slots) * heads * dim * 2;
}
} // namespace
Gemma4KVCache::Gemma4KVCache(const Gemma4Config &c, int cap, gemma4Stream_t st, bool reference, std::shared_ptr<MemoryPool> allocator) : config(c), memory_pool(allocator ? allocator : make_memory_pool()), max_cache_len(cap), linear_reference(reference), stream(st), layers(c.num_hidden_layers) {
    if (cap <= 0 || cap > c.max_position_embeddings) {
        throw std::runtime_error("invalid max_cache_len");
    }
    size_t pos_count = 0;
    for (auto &s : c.layer_specs) {
        if (s.owns_kv && s.is_sliding) {
            pos_count += *s.sliding_window;
        }
    }
    if (pos_count) {
        position_arena = std::make_shared<DeviceBuffer>(pos_count * sizeof(int32_t), memory_pool);
        ++allocation_count;
    }
    size_t offset = 0;
    for (auto &s : c.layer_specs) {
        auto &l = layers[s.layer_idx];
        if (!s.owns_kv) {
            continue;
        }
        l.slots = s.is_sliding && !reference ? *s.sliding_window : cap;
        size_t bytes = kv_bytes(l.slots, s.num_kv_heads, s.head_dim);
        l.k = std::make_shared<DeviceBuffer>(bytes, memory_pool);
        l.v = std::make_shared<DeviceBuffer>(bytes, memory_pool);
        allocation_count += 2;
        if (s.is_sliding) {
            l.positions = reinterpret_cast<int32_t *>(position_arena->data) + offset;
            offset += *s.sliding_window;
        }
    }
    reset_cursor_only();
}
Gemma4KVCache::~Gemma4KVCache() {
    if (!layers.empty()) {
        gemma4StreamSynchronize(stream);
    }
}
void Gemma4KVCache::release_storage() {
    prefill_transient_kv_.clear();
    layers.clear();
    position_arena.reset();
    current_seq_len_ = 0;
}
void Gemma4KVCache::reserve_prefill_storage(int T) {
    if (T < 1 || T > max_cache_len) {
        throw std::runtime_error("invalid prefill reservation");
    }
    for (auto &s : config.layer_specs) {
        if (!s.owns_kv || !s.is_sliding || linear_reference || T <= *s.sliding_window) {
            continue;
        }
        auto &l = prefill_transient_kv_[s.layer_idx];
        size_t bytes = kv_bytes(T, s.num_kv_heads, s.head_dim);
        l.slots = T;
        if (!l.k) {
            l.k = std::make_shared<DeviceBuffer>(bytes, memory_pool);
            l.v = std::make_shared<DeviceBuffer>(bytes, memory_pool);
        }
    }
}
void Gemma4KVCache::begin_step(int T, int pos) {
    if (T <= 0 || pos != current_seq_len_ || pos < 0 || T > max_cache_len - pos) {
        throw std::runtime_error("KV step position/capacity mismatch");
    }
    if (T > 1 && pos != 0) {
        throw std::runtime_error("KV cache accepts initial full prefill or single-token append; chunked append is unsupported");
    }
    if (!prefill_transient_kv_.empty()) {
        throw std::runtime_error("previous prefill transient was not released");
    }
}
void Gemma4KVCache::write(int index, const gemma4_bf16 *k, const gemma4_bf16 *v, int T, int pos) {
    const auto &s = config.layer_specs.at(index);
    auto &l = layers.at(index);
    if (!s.owns_kv || !k || !v || l.updated_until != pos) {
        throw std::runtime_error("invalid owner KV update order");
    }
    const bool ring = s.is_sliding && !linear_reference;
    if (ring && T > *s.sliding_window) {
        LayerKV temporary;
        temporary.slots = T;
        auto bytes = kv_bytes(T, s.num_kv_heads, s.head_dim);
        temporary.k = std::make_shared<DeviceBuffer>(bytes, memory_pool);
        temporary.v = std::make_shared<DeviceBuffer>(bytes, memory_pool);
        runtime_check(gemma4MemcpyAsync(temporary.k->data, k, bytes, gemma4MemcpyDeviceToDevice, stream), "transient K");
        runtime_check(gemma4MemcpyAsync(temporary.v->data, v, bytes, gemma4MemcpyDeviceToDevice, stream), "transient V");
        temporary.updated_until = pos + T;
        prefill_transient_kv_[index] = std::move(temporary);
        size_t transient = 0;
        for (auto &[i, t] : prefill_transient_kv_) {
            transient += t.k->bytes + t.v->bytes;
        }
        peak_transient_bytes = std::max(peak_transient_bytes, transient);
    }
    cache_write(k, l.k->bf(), T, s.num_kv_heads, s.head_dim, l.slots, pos, ring, stream);
    cache_write(v, l.v->bf(), T, s.num_kv_heads, s.head_dim, l.slots, pos, ring, stream);
    if (s.is_sliding) {
        cache_positions(l.positions, T, *s.sliding_window, pos, stream);
    }
    // Each owner has its own slot-position slice. Same-stream write -> position
    // publish -> local read -> shared consumers is the only supported schedule.
    l.updated_until = pos + T;
}
KVRead Gemma4KVCache::get_layer_kv(int index, int T, int pos) const {
    const auto &s = config.layer_specs.at(index);
    int source = s.kv_source_layer_idx;
    const auto &l = layers.at(source);
    if (!l.k || !l.v || l.updated_until != pos + T) {
        throw std::runtime_error("KV producer has not published this step");
    }
    auto temporary = prefill_transient_kv_.find(source);
    if (temporary != prefill_transient_kv_.end()) {
        auto &t = temporary->second;
        return {t.k->bf(), t.v->bf(), nullptr, 0, pos + T, t.slots, false};
    }
    bool ring = s.is_sliding && !linear_reference;
    int first = s.is_sliding && T <= 1 && current_seq_len_ > 0 ? std::max(0, pos + T - *s.sliding_window) : 0;
    return {l.k->bf(), l.v->bf(), ring ? l.positions : nullptr, first, pos + T - first, l.slots, ring};
}
void Gemma4KVCache::clear_prefill_transient() {
    if (prefill_transient_kv_.empty()) {
        return;
    }
    runtime_check(gemma4StreamSynchronize(stream), "finish transient consumers");
    prefill_transient_kv_.clear();
}
void Gemma4KVCache::finish_step(int total) {
    for (auto &s : config.layer_specs) {
        if (s.owns_kv && layers[s.layer_idx].updated_until != total) {
            throw std::runtime_error("incomplete owner KV updates");
        }
    }
    current_seq_len_ = total;
    clear_prefill_transient();
}
void Gemma4KVCache::reset_cursor_only() {
    clear_prefill_transient();
    current_seq_len_ = 0;
    for (auto &l : layers) {
        l.updated_until = 0;
    }
    if (position_arena) {
        runtime_check(gemma4MemsetAsync(position_arena->data, 0xff, position_arena->bytes, stream), "reset slot positions on device");
    }
}
nlohmann::json Gemma4KVCache::audit() const {
    nlohmann::json rows = nlohmann::json::array();
    size_t sliding = 0, global = 0, shared = 0, transient = 0;
    for (auto &[i, t] : prefill_transient_kv_) {
        transient += t.k->bytes + t.v->bytes;
    }
    for (auto &s : config.layer_specs) {
        auto &l = layers.at(s.layer_idx);
        auto &anchor = layers.at(s.kv_source_layer_idx);
        size_t bytes = l.k ? l.k->bytes + l.v->bytes : 0;
        if (!s.owns_kv) {
            shared += bytes;
        } else if (s.is_sliding) {
            sliding += bytes;
        } else {
            global += bytes;
        }
        rows.push_back({{"layer_idx", s.layer_idx}, {"owns_kv", s.owns_kv}, {"is_sliding", s.is_sliding}, {"source", s.kv_source_layer_idx}, {"physical_bytes", bytes}, {"owned_k_ptr", l.k ? reinterpret_cast<uintptr_t>(l.k->data) : 0}, {"owned_v_ptr", l.v ? reinterpret_cast<uintptr_t>(l.v->data) : 0}, {"k_ptr", reinterpret_cast<uintptr_t>(anchor.k->data)}, {"v_ptr", reinterpret_cast<uintptr_t>(anchor.v->data)}, {"slot_pos_ptr", reinterpret_cast<uintptr_t>(anchor.positions)}});
    }
    size_t metadata = position_arena ? position_arena->bytes : 0;
    return {{"sliding_bytes", sliding}, {"global_bytes", global}, {"shared_bytes", shared}, {"sliding_metadata_bytes", metadata}, {"physical_total_bytes", sliding + global + shared + metadata}, {"prefill_transient_bytes", transient}, {"peak_transient_bytes", peak_transient_bytes}, {"max_cache_len", max_cache_len}, {"current_seq_len", current_seq_len_}, {"allocation_count", allocation_count}, {"linear_reference", linear_reference}, {"layers", rows}};
}
} // namespace gemma4
#endif
