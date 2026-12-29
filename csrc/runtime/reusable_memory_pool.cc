#include "reusable_memory_pool.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
namespace infinilm::runtime {
ReusableMemoryPool::ReusableMemoryPool(Allocate a, Free f) : allocate_(std::move(a)), free_(std::move(f)) {
    if (!allocate_ || !free_) { throw std::invalid_argument("memory pool requires allocation/free callbacks"); }
}
ReusableMemoryPool::~ReusableMemoryPool() noexcept {
    // Shared buffer owners keep this pool alive. Raw-pointer clients must have
    // drained their execution stream before destroying their final pool owner.
    for (auto &entry : blocks_) {
        try { free_(entry.first); }
        catch (const std::exception &e) { std::fprintf(stderr, "memory pool cleanup: %s\n", e.what()); }
    }
}
void *ReusableMemoryPool::allocate(size_t bytes) {
    if (!bytes) { return nullptr; }
    std::lock_guard<std::mutex> lock(mutex_);
    auto &list = free_lists_[bytes];
    void *p = nullptr;
    if (!list.empty()) {
        p = list.back();
        list.pop_back();
        blocks_.at(p).in_use = true;
        --stats_.cached_free_blocks;
        stats_.cached_free_bytes -= bytes;
    } else {
        p = allocate_(bytes);
        if (!p) { throw std::runtime_error("memory pool allocator returned null"); }
        ++stats_.driver_alloc_count;
        try { blocks_.emplace(p, Block{bytes, true}); }
        catch (...) { free_(p); ++stats_.driver_free_count; throw; }
    }
    ++stats_.in_use_blocks;
    stats_.in_use_bytes += bytes;
    stats_.peak_in_use_bytes = std::max(stats_.peak_in_use_bytes, stats_.in_use_bytes);
    return p;
}
void ReusableMemoryPool::deallocate(void *ptr) {
    if (!ptr) { return; }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = blocks_.find(ptr);
    if (it == blocks_.end() || !it->second.in_use) { throw std::invalid_argument("memory pool unknown/double release"); }
    auto n = it->second.bytes;
    free_lists_.at(n).push_back(ptr);
    it->second.in_use = false;
    --stats_.in_use_blocks;
    stats_.in_use_bytes -= n;
    ++stats_.cached_free_blocks;
    stats_.cached_free_bytes += n;
}
void ReusableMemoryPool::trimMemory() {
    auto start = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.trim_count;
    stats_.last_trim_freed_bytes = 0;
    for (auto &entry : free_lists_) {
        auto &list = entry.second;
        while (!list.empty()) {
            auto p = list.back();
            free_(p);
            list.pop_back();
            blocks_.erase(p);
            ++stats_.driver_free_count;
            --stats_.cached_free_blocks;
            stats_.cached_free_bytes -= entry.first;
            stats_.last_trim_freed_bytes += entry.first;
        }
    }
    stats_.last_trim_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
}
ReusableMemoryPool::Stats ReusableMemoryPool::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}
} // namespace infinilm::runtime
