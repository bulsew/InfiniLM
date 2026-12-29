#pragma once
#include "gemma4_weights.hpp"
#include <infini/ops.h>
namespace gemma4 {
struct TensorView {
    gemma4_bf16 *data;
    std::vector<int64_t> shape;
};
class StrictDecoder {
public:
    Gemma4Config config;
    Gemma4Weights weights;
    gemma4Stream_t stream{};
    int capacity = 512, position = 0;
    bool probes_enabled = false;
    std::map<std::string, std::shared_ptr<DeviceBuffer>> work, cache_k, cache_v, cosines, sines;
    std::map<std::string, TensorView> probes;
    std::map<std::string, std::shared_ptr<DeviceBuffer>> probe_owners;
    explicit StrictDecoder(Gemma4Config, int);
    ~StrictDecoder();
    gemma4_bf16 *buffer(const std::string &, size_t);
    void reset_cache(int);
    void prepare_rope();
    void probe(const std::string &, gemma4_bf16 *, std::vector<int64_t>);
    void linear(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, int, int, int);
    void mm(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, bool = false);
    gemma4_bf16 *attention(const LayerSpec &, gemma4_bf16 *, int, int);
    gemma4_bf16 *layer(const LayerSpec &, gemma4_bf16 *, gemma4_bf16 *, int, int);
    gemma4_bf16 *forward(const int64_t *, int, int, bool = false);
};
} // namespace gemma4
