#pragma once
#include <chrono>
#include <cstddef>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace infinilm::runtime {
// Exact-size reuse for stream-ordered dynamic allocations. Callers must join
// all users before trim/destruction; returning a block does not synchronize.
class ReusableMemoryPool {
public:
    struct Stats {
        size_t in_use_blocks = 0, in_use_bytes = 0;
        size_t cached_free_blocks = 0, cached_free_bytes = 0;
        size_t peak_in_use_bytes = 0, driver_alloc_count = 0, driver_free_count = 0;
        size_t trim_count = 0, last_trim_freed_bytes = 0;
        double last_trim_ms = 0;
    };
    using Allocate = std::function<void *(size_t)>;
    using Free = std::function<void(void *)>;
    ReusableMemoryPool(Allocate, Free);
    ~ReusableMemoryPool() noexcept;
    ReusableMemoryPool(const ReusableMemoryPool &) = delete;
    ReusableMemoryPool &operator=(const ReusableMemoryPool &) = delete;
    void *allocate(size_t bytes);
    void deallocate(void *ptr);
    void trimMemory();
    Stats stats() const;
private:
    struct Block { size_t bytes; bool in_use; };
    Allocate allocate_;
    Free free_;
    mutable std::mutex mutex_;
    std::map<size_t, std::vector<void *>> free_lists_;
    std::unordered_map<void *, Block> blocks_;
    Stats stats_;
};
} // namespace infinilm::runtime
