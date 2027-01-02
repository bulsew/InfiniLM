#ifdef GEMMA4_WITH_METAX
#include "gemma4_memory_plan.hpp"
#include "gemma4_strict_decoder.hpp"
namespace gemma4 {
void StrictDecoder::release_dynamic_storage() {
    probes.clear();
    probe_owners.clear();
    work.clear();
    cosines.clear();
    sines.clear();
    if (kv_cache) {
        kv_cache->release_storage();
        kv_cache.reset();
    }
    if (eager_attention) {
        eager_attention->release_workspace();
    }
    chronological_kv_reserved_view_bytes = 0;
    image_groups = nullptr;
    position = 0;
    capacity = 0;
}
void StrictDecoder::trim_memory(bool release_dynamic) {
    std::lock_guard<std::recursive_mutex> lock(execution_mutex);
    if (release_dynamic) {
        release_dynamic_storage();
    }
    runtime_check(gemma4StreamSynchronize(stream), "trim memory stream drain");
    memory_pool->trimMemory();
}
void StrictDecoder::reset_cache_with_observer(int cap, const std::function<void(const nlohmann::json &)> &observer) {
    std::lock_guard<std::recursive_mutex> lock(execution_mutex);
    if (cap <= 0 || cap > config.max_position_embeddings) {
        throw std::runtime_error("[Gemma4Memory] invalid cache capacity");
    }
    if (kv_cache && cap == capacity && kv_cache->linear_reference == linear_reference) {
        reset_cursor_only();
        probes.clear();
        probe_owners.clear();
        return;
    }
    const int old = capacity;
    release_dynamic_storage();
    runtime_check(gemma4StreamSynchronize(stream), "cross-capacity stream drain");
    memory_pool->trimMemory();
    size_t free = 0, total = 0;
    runtime_check(gemma4MemGetInfo(&free, &total), "physical memory precheck");
    auto plan = make_memory_plan(config, cap, linear_reference);
    last_reset_report = {{"old_capacity", old}, {"new_capacity", cap}, {"phases", {"Release", "Sync", "Trim", "Precheck"}}, {"after_trim_pool", pool_stats_json(memory_pool->stats())}, {"after_trim_free_bytes", free}, {"device_total_bytes", total}, {"plan", plan.json()}, {"precheck_passed", false}, {"allocation_completed", false}};
    if (observer) {
        observer(last_reset_report);
    }
    if (plan.total_bytes() > free) {
        throw std::runtime_error("[Gemma4Memory] physical precheck rejected capacity=" + std::to_string(cap) + " required_bytes=" + std::to_string(plan.total_bytes()) + " free_bytes=" + std::to_string(free) + "; old dynamic storage released, stream drained, pool trimmed");
    }
    last_reset_report["precheck_passed"] = true;
    last_reset_report["phases"].push_back("Allocate");
    try {
        kv_cache = std::make_unique<Gemma4KVCache>(config, cap, stream, linear_reference, memory_pool);
        capacity = cap;
        prepare_rope();
        last_reset_report["allocation_completed"] = true;
    } catch (const std::exception &e) {
        release_dynamic_storage();
        runtime_check(gemma4StreamSynchronize(stream), "failed reset drain");
        memory_pool->trimMemory();
        throw std::runtime_error(std::string("[Gemma4Memory] allocation rollback: ") + e.what());
    }
}
void StrictDecoder::materialize_memory_plan() {
    std::lock_guard<std::recursive_mutex> lock(execution_mutex);
    if (!kv_cache) {
        throw std::runtime_error("[Gemma4Memory] cache is released");
    }
    auto plan = make_memory_plan(config, capacity, linear_reference);
    for (auto &b : plan.work_bytes) { buffer(b.first, (b.second + 1) / 2); }
    eager_attention->reserve_workspace(plan.attention_bytes, stream);
    kv_cache->reserve_prefill_storage(capacity);
    // Actually touch reserved device pages; no weight or attention arithmetic
    // is simulated by this lifecycle-only reservation helper.
    for (auto &b : work) { runtime_check(gemma4MemsetAsync(b.second->data, 0, b.second->bytes, stream), "touch activation reservation"); }
    for (auto &b : kv_cache->layers) {
        if (b.k) {
            runtime_check(gemma4MemsetAsync(b.k->data, 0, b.k->bytes, stream), "touch key reservation");
        }
        if (b.v) {
            runtime_check(gemma4MemsetAsync(b.v->data, 0, b.v->bytes, stream), "touch value reservation");
        }
    }
    for (auto &b : kv_cache->prefill_transient_kv_) {
        runtime_check(gemma4MemsetAsync(b.second.k->data, 0, b.second.k->bytes, stream), "touch transient key reservation");
        runtime_check(gemma4MemsetAsync(b.second.v->data, 0, b.second.v->bytes, stream), "touch transient value reservation");
    }
    runtime_check(gemma4StreamSynchronize(stream), "materialized memory plan ready");
}
} // namespace gemma4
#endif
