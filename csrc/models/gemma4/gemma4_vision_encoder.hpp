#pragma once
#include "gemma4_weights.hpp"
#include <mutex>
namespace gemma4 {
constexpr int kVisionQueryChunkSize = 512;
constexpr int kVisionHeadGroupSize = 1;
constexpr int kVisionBlasQueryPadding = 1024;
constexpr size_t kVisionBlasWorkspaceBytes = 8 * 1024 * 1024;
class Gemma4VisionEncoder {
    Gemma4Config config_;
    std::shared_ptr<MemoryPool> pool_;
    void *blas_ = nullptr;
    std::shared_ptr<DeviceBuffer> rope_inv_freq_;
    size_t peak_workspace_bytes_ = 0;
    int reference_batch_ = 1;
    int probe_layer_ = -1;
    mutable std::mutex mutex_;
    void probe(const std::string &, const gemma4_bf16 *, int, int, gemma4Stream_t);
    void linear(const gemma4_bf16 *, gemma4_bf16 *, gemma4_bf16 *, const std::string &, int, int, int, bool, gemma4Stream_t);
    void attention(const gemma4_bf16 *, const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, float *, const int32_t *, int, gemma4Stream_t, int = 1);

public:
    Gemma4Weights weights;
    bool probes_enabled = false;
    std::map<std::string, std::shared_ptr<DeviceBuffer>> probe_buffers;
    std::map<std::string, std::vector<int64_t>> probe_shapes;
    void enable_probes(bool);
    explicit Gemma4VisionEncoder(const std::string &);
    ~Gemma4VisionEncoder();
    // Device inputs: FP32 [N,3*patch_size^2] pixels and int32 [N,2] positions.
    // Valid coordinates form a complete width*height rectangle; remaining
    // patches have negative coordinates. Out/tower are caller-owned BF16
    // [width*height/pool_size^2, text_hidden/vision_hidden] device buffers.
    // Calls complete the supplied stream before releasing pooled activations.
    void encode(const float *, const int32_t *, gemma4_bf16 *, int, int, int, gemma4Stream_t, gemma4_bf16 * = nullptr, int reference_batch = 1);
    void attention_probe(const gemma4_bf16 *, const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, const int32_t *, int, gemma4Stream_t);
    nlohmann::json audit() const;
    nlohmann::json trim_memory();
};
} // namespace gemma4
