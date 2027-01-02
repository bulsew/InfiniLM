#pragma once
#include "gemma4_eager_attention.hpp"
#include "gemma4_kv_cache.hpp"
#include "gemma4_weights.hpp"
#include "kernels/gemma4_multimodal_kernels.h"
#include <functional>
#include <infini/ops.h>
#include <mutex>
namespace gemma4 {
struct TensorView {
    gemma4_bf16 *data;
    std::vector<int64_t> shape;
};
class StrictDecoder {
public:
    Gemma4Config config;
    Gemma4Weights weights;
    std::shared_ptr<MemoryPool> memory_pool;
    mutable std::recursive_mutex execution_mutex;
    nlohmann::json last_reset_report;
    gemma4Stream_t stream{};
    bool owns_stream = true;
    int capacity = 512, position = 0;
    bool probes_enabled = false;
    // Offline-only last-step snapshots. No host copies occur in forward().
    bool diagnostic_logits_enabled = false;
    int diagnostic_detail_layer = -1;
    int diagnostic_prompt_rows = 0, diagnostic_total_rows = 0;
    size_t diagnostic_forward_calls = 0;
    size_t chronological_kv_peak_bytes = 0;
    size_t chronological_kv_reserved_view_bytes = 0;
    const int32_t *image_groups = nullptr;
    std::map<std::string, std::shared_ptr<DeviceBuffer>> work, cosines, sines;
    std::unique_ptr<Gemma4KVCache> kv_cache;
    bool linear_reference = false;
    std::unique_ptr<Gemma4EagerAttention> eager_attention;
    std::map<std::string, TensorView> probes;
    std::map<std::string, std::shared_ptr<DeviceBuffer>> probe_owners;
    explicit StrictDecoder(Gemma4Config, int, gemma4Stream_t borrowed_stream = nullptr);
    ~StrictDecoder();
    gemma4_bf16 *buffer(const std::string &, size_t);
    void reset_cache(int);
    void reset_cache_with_observer(int, const std::function<void(const nlohmann::json &)> &);
    void release_dynamic_storage();
    void trim_memory(bool release_dynamic = false);
    void materialize_memory_plan();
    void reset_cursor_only();
    void set_linear_reference(bool);
    void prepare_rope();
    void probe(const std::string &, gemma4_bf16 *, std::vector<int64_t>);
    void linear(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, int, int, int);
    void normalise(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, int, int, int, float);
    size_t chronological_kv_workspace_bytes() const;
    void mm(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, bool = false);
    gemma4_bf16 *attention(const LayerSpec &, gemma4_bf16 *, int, int);
    gemma4_bf16 *layer(const LayerSpec &, gemma4_bf16 *, gemma4_bf16 *, int, int);
    gemma4_bf16 *forward(const int64_t *, int, int, bool = false, const std::vector<ScatterRows> * = nullptr);
};
} // namespace gemma4
