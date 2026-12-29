#ifdef GEMMA4_WITH_METAX
#include "gemma4_weights.hpp"
#include <limits>
namespace gemma4 {
void runtime_check(gemma4Error_t e, const char *where) {
    if (e) {
        throw std::runtime_error(std::string("[Gemma4 Runtime] ") + where + ": " + gemma4GetErrorString(e));
    }
}
DeviceBuffer::DeviceBuffer(size_t n) : bytes(n) {
    if (n) {
        runtime_check(gemma4Malloc(&data, n), "allocate");
    }
}
DeviceBuffer::~DeviceBuffer() {
    if (data) {
        gemma4Free(data);
    }
}
Gemma4Weights::Gemma4Weights(const Gemma4Config &c) {
    auto add = [&](std::string n, std::vector<int64_t> s) { expected["model.language_model." + n] = s; };
    int H = c.hidden_size, L = c.num_hidden_layers, P = c.hidden_size_per_layer_input;
    add("embed_tokens.weight", {c.vocab_size, H});
    add("norm.weight", {H});
    if (P) {
        add("embed_tokens_per_layer.weight", {c.vocab_size_per_layer_input, int64_t(L) * P});
        add("per_layer_model_projection.weight", {int64_t(L) * P, H});
        add("per_layer_projection_norm.weight", {P});
    }
    if (!c.tie_word_embeddings) {
        expected["lm_head.weight"] = {c.vocab_size, H};
    }
    for (auto &s : c.layer_specs) {
        std::string pre = "layers." + std::to_string(s.layer_idx) + ".";
        int D = s.head_dim, Q = s.num_q_heads, K = s.num_kv_heads, F = s.ffn_intermediate_size;
        add(pre + "self_attn.q_proj.weight", {Q * D, H});
        add(pre + "self_attn.o_proj.weight", {H, Q * D});
        add(pre + "self_attn.q_norm.weight", {D});
        if (s.owns_kv) {
            add(pre + "self_attn.k_proj.weight", {K * D, H});
            add(pre + "self_attn.k_norm.weight", {D});
            if (s.has_v_proj) {
                add(pre + "self_attn.v_proj.weight", {K * D, H});
            }
        }
        for (auto n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
            add(pre + n + ".weight", {H});
        }
        add(pre + "mlp.gate_proj.weight", {F, H});
        add(pre + "mlp.up_proj.weight", {F, H});
        add(pre + "mlp.down_proj.weight", {H, F});
        add(pre + "layer_scalar", {1});
        if (s.has_ple) {
            add(pre + "per_layer_input_gate.weight", {P, H});
            add(pre + "per_layer_projection.weight", {H, P});
            add(pre + "post_per_layer_input_norm.weight", {H});
        }
    }
}
void Gemma4Weights::allocate_weight_on_device(const std::string &n, const std::vector<int64_t> &shape) {
    if (!expected.count(n) || expected.at(n) != shape || entries.count(n)) {
        throw std::runtime_error("unexpected/duplicate weight or shape: " + n);
    }
    size_t count = 1;
    for (auto d : shape) {
        if (d <= 0 || size_t(d) > std::numeric_limits<size_t>::max() / count / 2) {
            throw std::runtime_error("weight size overflow");
        }
        count *= d;
    }
    entries[n] = {std::make_shared<DeviceBuffer>(count * 2), shape, 0};
}
void Gemma4Weights::copy_weight_slice_h2d(const std::string &n, uintptr_t ptr, size_t offset, size_t bytes) {
    auto &e = entries.at(n);
    if (!ptr || offset != e.copied || offset > e.storage->bytes || bytes > e.storage->bytes - offset) {
        throw std::runtime_error("invalid weight slice: " + n);
    }
    runtime_check(gemma4MemcpyAsync(static_cast<char *>(e.storage->data) + offset, reinterpret_cast<void *>(ptr), bytes, gemma4MemcpyHostToDevice, nullptr), "weight H2D");
    runtime_check(gemma4StreamSynchronize(nullptr), "retain source until H2D completes");
    e.copied += bytes;
}
gemma4_bf16 *Gemma4Weights::get(const std::string &n) const {
    const auto &e = entries.at(n);
    if (e.copied != e.storage->bytes) {
        throw std::runtime_error("incomplete weight: " + n);
    }
    return e.storage->bf();
}
void Gemma4Weights::assert_all_resident_on_metax0() const {
    if (entries.size() != expected.size()) {
        throw std::runtime_error("missing text weights");
    }
    for (auto &[n, e] : entries) {
        if (e.copied != e.storage->bytes) {
            throw std::runtime_error("incomplete weight " + n);
        }
        mcPointerAttribute_t p{};
        runtime_check(mcPointerGetAttributes(&p, e.storage->data), "weight pointer audit");
        if (p.device != 0 || p.memoryType != mcMemoryTypeDevice) {
            throw std::runtime_error("weight is not resident on device 0: " + n);
        }
    }
}
nlohmann::json Gemma4Weights::audit() const {
    assert_all_resident_on_metax0();
    size_t bytes = 0;
    for (auto &[n, e] : entries) {
        bytes += e.storage->bytes;
    }
    return {{"cpu_tensors", 0}, {"metax0_tensors", entries.size()}, {"device_bytes", bytes}};
}
} // namespace gemma4

#endif
