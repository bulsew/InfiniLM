#ifdef GEMMA4_WITH_METAX
#include "gemma4_strict_decoder.hpp"
#include "kernels/gemma4_cache_kernels.h"
#include "kernels/gemma4_dense_kernels.h"
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
namespace gemma4 {
namespace {
infini::ops::Tensor tensor(const gemma4_bf16 *p, std::vector<int64_t> s) { return infini::ops::Tensor{const_cast<gemma4_bf16 *>(p), s, infini::ops::DataType::kBFloat16, {infini::ops::Device::Type::kMetax, 0}}; }
#if defined(__x86_64__)
__attribute__((target("avx512f"))) void vector_pow16(void *fn, float theta, const float *exponents, float *result) {
    using Function = __m512 (*)(__m512, __m512);
    _mm512_storeu_ps(result, reinterpret_cast<Function>(fn)(_mm512_set1_ps(theta), _mm512_loadu_ps(exponents)));
}
__attribute__((target("avx2"))) void vector_pow8(void *fn, float theta, const float *exponents, float *result) {
    using Function = __m256 (*)(__m256, __m256);
    _mm256_storeu_ps(result, reinterpret_cast<Function>(fn)(_mm256_set1_ps(theta), _mm256_loadu_ps(exponents)));
}
#endif
std::vector<float> rotary_powers(float theta, int head_dim) {
    // Match the installed reference's CPU vector power during configuration
    // initialization. Scalar libm powf differs by an FP32 ULP at some exponents.
    // This stages no activations and performs no host tensor fallback.
    std::vector<float> exponents(head_dim / 2), result(exponents.size());
    for (size_t j = 0; j < exponents.size(); ++j) exponents[j] = float(2 * j) / head_dim;
    size_t j = 0;
#if defined(__x86_64__)
    static void *provider = dlopen("libtorch_cpu.so", RTLD_LAZY | RTLD_LOCAL);
    if (!provider) throw std::runtime_error("rotary initialization requires the installed CPU vector math provider");
    const char *forced = std::getenv("ATEN_CPU_CAPABILITY");
    const bool allow512 = !forced || std::string(forced) == "avx512";
    const bool allow256 = !forced || std::string(forced) != "default";
    if (allow512 && __builtin_cpu_supports("avx512f")) {
        auto fn = dlsym(provider, "Sleef_powf16_u10avx512f");
        if (!fn) throw std::runtime_error("missing reference AVX512 vector power symbol");
        for (; j + 16 <= result.size(); j += 16) vector_pow16(fn, theta, exponents.data() + j, result.data() + j);
    } else if (allow256 && __builtin_cpu_supports("avx2")) {
        auto fn = dlsym(provider, "Sleef_powf8_u10avx2");
        if (!fn) throw std::runtime_error("missing reference AVX2 vector power symbol");
        for (; j + 8 <= result.size(); j += 8) vector_pow8(fn, theta, exponents.data() + j, result.data() + j);
    }
#endif
    for (; j < result.size(); ++j) result[j] = std::pow(theta, exponents[j]);
    return result;
}
} // namespace
StrictDecoder::StrictDecoder(Gemma4Config c, int cap, gemma4Stream_t borrowed_stream) : config(std::move(c)), weights(config), memory_pool(make_memory_pool()) {
    if (config.enable_moe_block || config.attention_bias || config.hidden_activation != "gelu_pytorch_tanh") {
        throw std::runtime_error("strict dense decoder requires bias-free dense tanh-GELU configuration");
    }
    if (borrowed_stream) {
        stream = borrowed_stream;
        owns_stream = false;
    } else {
        runtime_check(gemma4StreamCreate(&stream), "create decoder stream");
    }
    eager_attention = std::make_unique<Gemma4EagerAttention>(memory_pool);
    reset_cache(cap);
}
StrictDecoder::~StrictDecoder() {
    if (stream) {
        gemma4StreamSynchronize(stream);
        release_dynamic_storage();
        memory_pool->trimMemory();
        eager_attention.reset();
        if (owns_stream) {
            gemma4StreamDestroy(stream);
        }
    }
}
gemma4_bf16 *StrictDecoder::buffer(const std::string &n, size_t count) {
    auto &b = work[n];
    if (!b || b->bytes < count * 2) {
        b = std::make_shared<DeviceBuffer>(count * 2, memory_pool);
    }
    return b->bf();
}
void StrictDecoder::reset_cache(int cap) { reset_cache_with_observer(cap, {}); }
void StrictDecoder::reset_cursor_only() {
    std::lock_guard<std::recursive_mutex> lock(execution_mutex);
    if (!kv_cache) {
        throw std::runtime_error("[Gemma4Memory] cache is released; reset capacity before use");
    }
    kv_cache->reset_cursor_only();
    position = 0;
    image_groups = nullptr;
}
void StrictDecoder::set_linear_reference(bool yes) {
    std::lock_guard<std::recursive_mutex> lock(execution_mutex);
    if (position) {
        throw std::runtime_error("change cache mode only before forward");
    }
    linear_reference = yes;
    reset_cache(capacity);
}
void StrictDecoder::prepare_rope() {
    cosines.clear();
    sines.clear();
    for (auto &s : config.layer_specs) {
        if (cosines.count(s.layer_type)) {
            continue;
        }
        std::vector<float> inverse(s.head_dim / 2);
        auto powers = rotary_powers(float(s.rope_theta), s.head_dim);
        for (int j = 0; j < s.head_dim / 2; ++j) {
            inverse[j] = j < s.rotary_half_pairs ? 1.0F / powers[j] / float(s.rope_factor) : 0.0F;
        }
        auto cb = std::make_shared<DeviceBuffer>(size_t(capacity) * s.head_dim * 2, memory_pool), sb = std::make_shared<DeviceBuffer>(cb->bytes, memory_pool);
        DeviceBuffer frequency(inverse.size() * sizeof(float));
        runtime_check(gemma4MemcpyAsync(frequency.data, inverse.data(), frequency.bytes, gemma4MemcpyHostToDevice, stream), "rotary frequency upload");
        dense_prepare_rope(static_cast<const float *>(frequency.data), cb->bf(), sb->bf(), capacity, s.head_dim, stream);
        runtime_check(gemma4StreamSynchronize(stream), "device rotary tables complete");
        cosines[s.layer_type] = cb;
        sines[s.layer_type] = sb;
    }
}
void StrictDecoder::probe(const std::string &name, gemma4_bf16 *p, std::vector<int64_t> shape) {
    if (!probes_enabled) {
        return;
    }
    size_t n = 1;
    for (auto d : shape) {
        n *= d;
    }
    auto b = std::make_shared<DeviceBuffer>(n * 2, memory_pool);
    runtime_check(gemma4MemcpyAsync(b->data, p, n * 2, gemma4MemcpyDeviceToDevice, stream), "probe snapshot");
    probe_owners[name] = b;
    probes[name] = {b->bf(), shape};
}
void StrictDecoder::mm(const gemma4_bf16 *a, const gemma4_bf16 *b, gemma4_bf16 *y, int batch, int M, int N, int K, bool tb) {
    using namespace infini::ops;
    Handle h;
    h.set_stream(stream);
    Config cfg;
    cfg.set_implementation_index(0);
    std::vector<int64_t> as{batch, M, K}, bs = tb ? std::vector<int64_t>{batch, N, K} : std::vector<int64_t>{batch, K, N}, ys{batch, M, N};
    Gemm::Call(h, cfg, tensor(a, as), tensor(b, bs), std::optional<Tensor>{}, std::optional<float>{1}, std::optional<float>{0}, std::optional<int>{0}, std::optional<int>{tb ? 1 : 0}, tensor(y, ys));
}
void StrictDecoder::linear(const gemma4_bf16 *x, const gemma4_bf16 *w, gemma4_bf16 *y, int T, int out, int in) {
    if (diagnostic_prompt_rows > 0 && T == diagnostic_total_rows) {
        mm(x, w, y, 1, diagnostic_prompt_rows, out, in, true);
        for (int row = diagnostic_prompt_rows; row < T; ++row) {
            mm(x + size_t(row) * in, w, y + size_t(row) * out, 1, 1, out, in, true);
        }
    } else {
        mm(x, w, y, 1, T, out, in, true);
    }
}
void StrictDecoder::normalise(const gemma4_bf16 *x, const gemma4_bf16 *w, gemma4_bf16 *y,
                              int tokens, int rows_per_token, int width, float eps) {
    if (diagnostic_prompt_rows > 0 && tokens == diagnostic_total_rows) {
        rmsnorm_bf16(x, w, y, diagnostic_prompt_rows * rows_per_token, width, eps, stream, true);
        for (int row = diagnostic_prompt_rows; row < tokens; ++row) {
            size_t offset = size_t(row) * rows_per_token * width;
            rmsnorm_bf16(x + offset, w, y + offset, rows_per_token, width, eps, stream, true);
        }
    } else {
        rmsnorm_bf16(x, w, y, tokens * rows_per_token, width, eps, stream, true);
    }
}
size_t StrictDecoder::chronological_kv_workspace_bytes() const {
    return chronological_kv_reserved_view_bytes;
}
gemma4_bf16 *StrictDecoder::attention(const LayerSpec &s, gemma4_bf16 *x, int T, int pos) {
    int H = config.hidden_size, D = s.head_dim, Q = s.num_q_heads, K = s.num_kv_heads, N = pos + T;
    std::string p = "model.language_model.layers." + std::to_string(s.layer_idx) + ".self_attn.";
    auto q = buffer("q", size_t(T) * Q * D), qn = buffer("qn", size_t(T) * Q * D), qr = buffer("qr", size_t(T) * Q * D);
    linear(x, weights.get(p + "q_proj.weight"), q, T, Q * D, H);
    normalise(q, weights.get(p + "q_norm.weight"), qn, T, Q, D, s.rms_norm_eps);
    auto tag = "text_s16.layer_" + std::to_string(s.layer_idx) + ".";
    probe(tag + "q_norm", qn, {1, T, Q, D});
    dense_rope(qn, qr, cosines.at(s.layer_type)->bf(), sines.at(s.layer_type)->bf(), T, Q, D, pos, stream);
    if (probes_enabled) {
        auto qp = buffer("qp", size_t(T) * Q * D);
        dense_pack_q(qr, qp, T, Q, D, stream);
        probe(tag + "rope_q", qp, {1, Q, T, D});
    }
    if (s.owns_kv) {
        auto k = buffer("k", size_t(T) * K * D), kn = buffer("kn", size_t(T) * K * D), kr = buffer("kr", size_t(T) * K * D), v = buffer("v", size_t(T) * K * D), vn = buffer("vn", size_t(T) * K * D);
        linear(x, weights.get(p + "k_proj.weight"), k, T, K * D, H);
        // Value branches from rawK before key normalization and positional rotation.
        if (s.attention_k_eq_v) {
            normalise(k, nullptr, vn, T, K, D, s.rms_norm_eps);
        } else {
            linear(x, weights.get(p + "v_proj.weight"), v, T, K * D, H);
            normalise(v, nullptr, vn, T, K, D, s.rms_norm_eps);
        }
        normalise(k, weights.get(p + "k_norm.weight"), kn, T, K, D, s.rms_norm_eps);
        probe(tag + "k_norm", kn, {1, T, K, D});
        probe(tag + "v_norm", vn, {1, T, K, D});
        dense_rope(kn, kr, cosines.at(s.layer_type)->bf(), sines.at(s.layer_type)->bf(), T, K, D, pos, stream);
        if (probes_enabled) {
            auto kp = buffer("kp_probe", size_t(T) * K * D);
            dense_pack_q(kr, kp, T, K, D, stream);
            probe(tag + "rope_k", kp, {1, K, T, D});
        }
        kv_cache->write(s.layer_idx, kr, vn, T, pos);
    }
    const auto view = kv_cache->get_layer_kv(s.layer_idx, T, pos);
    N = view.count;
    if (probes_enabled && !s.owns_kv) {
        auto borrowed = buffer("borrowed_k_probe", size_t(K) * N * D);
        cache_gather(view.k, borrowed, N, K, K, D, view.first, view.slots, view.ring, stream);
        probe(tag + "rope_k", borrowed, {1, K, N, D});
    }
    auto joined = buffer("joined", size_t(Q) * T * D);
    // Storage remains a fixed-size ring. Decode consumes a bounded KV-head
    // chronological view so FP32 Softmax/PV reductions match logical time.
    auto key = view.k + (view.ring ? 0 : size_t(view.first) * K * D);
    auto value = view.v + (view.ring ? 0 : size_t(view.first) * K * D);
    auto positions = view.positions;
    if (view.ring && T == 1 && kv_cache->current_seq_len_ > 0) {
        if (view.first % view.slots) {
            size_t kv_bytes = (size_t(N) * K * D * 2 + 255) & ~size_t(255);
            size_t view_bytes = 2 * kv_bytes + size_t(N) * 4;
            auto arena = static_cast<unsigned char *>(eager_attention->reserve_auxiliary_workspace(size_t(Q) * N * 4, view_bytes, stream));
            auto chronological_k = reinterpret_cast<gemma4_bf16 *>(arena);
            auto chronological_v = reinterpret_cast<gemma4_bf16 *>(arena + kv_bytes);
            auto chronological_positions = reinterpret_cast<int32_t *>(arena + 2 * kv_bytes);
            cache_read_chronological(view.k, view.v, view.positions, chronological_k, chronological_v, chronological_positions,
                                     N, K, D, view.first, view.slots, stream);
            key = chronological_k;
            value = chronological_v;
            positions = chronological_positions;
            chronological_kv_reserved_view_bytes = view_bytes;
            chronological_kv_peak_bytes = std::max(chronological_kv_peak_bytes, view_bytes);
        }
    }
    if (diagnostic_prompt_rows > 0 && (T == diagnostic_total_rows || pos >= diagnostic_prompt_rows)) {
        // Independent one-forward recomputation. All prefix K/V were produced
        // above in this layer; no prior-forward cache state is imported.
        auto run_prefix_query = [&](int local, int absolute) {
            int count = absolute + 1;
            auto current_k = key;
            auto current_v = value;
            int first = 0;
            if (s.is_sliding) {
                const int window = *s.sliding_window;
                count = std::min(count, window);
                first = absolute + 1 - count;
                current_k += size_t(first) * K * D;
                current_v += size_t(first) * K * D;
            }
            eager_attention->run(qr + size_t(local) * Q * D, current_k, current_v,
                                 joined + size_t(local) * Q * D, 1, count, Q, K, D, absolute, first,
                                 s.sliding_window.value_or(0), float(s.attn_scaling), stream, nullptr, image_groups);
        };
        if (T == diagnostic_total_rows) {
            eager_attention->run(qr, key, value, joined, diagnostic_prompt_rows, diagnostic_prompt_rows, Q, K, D, 0, 0,
                                 s.sliding_window.value_or(0), float(s.attn_scaling), stream, nullptr, image_groups);
            for (int row = diagnostic_prompt_rows; row < T; ++row) run_prefix_query(row, row);
        } else {
            run_prefix_query(0, pos);
        }
    } else {
        eager_attention->run(qr, key, value, joined, T, N, Q, K, D, pos,
                             positions ? 0 : view.first, s.sliding_window.value_or(0),
                             float(s.attn_scaling), stream, positions, image_groups);
    }
    probe(tag + "attn_out", joined, {1, T, Q, D});
    auto output = buffer("attn_projected", size_t(T) * H);
    linear(joined, weights.get(p + "o_proj.weight"), output, T, H, Q * D);
    return output;
}
gemma4_bf16 *StrictDecoder::layer(const LayerSpec &s, gemma4_bf16 *x, gemma4_bf16 *ple, int T, int pos) {
    int H = config.hidden_size, F = s.ffn_intermediate_size, P = s.ple_dim;
    size_t n = size_t(T) * H;
    std::string p = "model.language_model.layers." + std::to_string(s.layer_idx) + ".";
    auto detail = [&](const std::string &suffix, gemma4_bf16 *value, int width) {
        if (probes_enabled && diagnostic_detail_layer == s.layer_idx) {
            probe("diagnostic.layer_" + std::to_string(s.layer_idx) + "." + suffix, value, {1, T, width});
        }
    };
    auto norm = buffer("norm", n);
    normalise(x, weights.get(p + "input_layernorm.weight"), norm, T, 1, H, s.rms_norm_eps);
    detail("input_layernorm", norm, H);
    auto a = attention(s, norm, T, pos);
    detail("self_attn.o_proj", a, H);
    normalise(a, weights.get(p + "post_attention_layernorm.weight"), norm, T, 1, H, s.rms_norm_eps);
    detail("post_attention_layernorm", norm, H);
    dense_binary(x, norm, x, n, 0, 1, stream);
    detail("attention_residual", x, H);
    normalise(x, weights.get(p + "pre_feedforward_layernorm.weight"), norm, T, 1, H, s.rms_norm_eps);
    detail("pre_feedforward_layernorm", norm, H);
    auto gate = buffer("gate", size_t(T) * F), up = buffer("up", size_t(T) * F), act = buffer("act", size_t(T) * F);
    linear(norm, weights.get(p + "mlp.gate_proj.weight"), gate, T, F, H);
    linear(norm, weights.get(p + "mlp.up_proj.weight"), up, T, F, H);
    detail("mlp.gate_proj", gate, F);
    detail("mlp.up_proj", up, F);
    dense_geglu(gate, up, act, size_t(T) * F, stream);
    detail("mlp.activation", act, F);
    auto ff = buffer("ff", n);
    linear(act, weights.get(p + "mlp.down_proj.weight"), ff, T, H, F);
    detail("mlp.down_proj", ff, H);
    normalise(ff, weights.get(p + "post_feedforward_layernorm.weight"), norm, T, 1, H, s.rms_norm_eps);
    detail("post_feedforward_layernorm", norm, H);
    dense_binary(x, norm, x, n, 0, 1, stream);
    detail("ffn_residual", x, H);
    if (P) {
        auto g = buffer("plegate", size_t(T) * P), pi = buffer("pleslice", size_t(T) * P), one = buffer("pleones", size_t(T) * P);
        linear(x, weights.get(p + "per_layer_input_gate.weight"), g, T, P, H);
        detail("per_layer_input_gate", g, P);
        // GeGLU(gate, ple_slice) implements GELU(gate) * this layer's PLE input.
        dense_ple_slice(ple, pi, T, config.num_hidden_layers, P, s.layer_idx, stream);
        dense_geglu(g, pi, one, size_t(T) * P, stream);
        detail("ple_activation", one, P);
        linear(one, weights.get(p + "per_layer_projection.weight"), ff, T, H, P);
        detail("per_layer_projection", ff, H);
        normalise(ff, weights.get(p + "post_per_layer_input_norm.weight"), norm, T, 1, H, s.rms_norm_eps);
        detail("post_per_layer_input_norm", norm, H);
        dense_binary(x, norm, x, n, 0, 1, stream);
    }
    dense_scalar(x, weights.get(p + "layer_scalar"), x, n, stream);
    probe("text_s16.layer_" + std::to_string(s.layer_idx) + ".output", x, {1, T, H});
    return x;
}
gemma4_bf16 *StrictDecoder::forward(const int64_t *ids, int T, int pos, bool all_logits, const std::vector<ScatterRows> *scatter) {
    std::lock_guard<std::recursive_mutex> lock(execution_mutex);
    if (diagnostic_logits_enabled) ++diagnostic_forward_calls;
    if (!kv_cache) {
        throw std::runtime_error("[Gemma4Memory] cache is released; reset capacity before forward");
    }
    if (T <= 0 || pos < 0 || pos != position || pos + T > capacity) {
        throw std::runtime_error("invalid forward position or cache capacity");
    }
    kv_cache->begin_step(T, pos);
    int H = config.hidden_size, P = config.hidden_size_per_layer_input, L = config.num_hidden_layers, V = config.vocab_size;
    auto x = buffer("hidden", size_t(T) * H);
    const int64_t *embed_ids = ids, *ple_ids = ids;
    if (scatter) {
        auto e = reinterpret_cast<int64_t *>(buffer("mm_embed_ids", size_t(T) * 4));
        auto p = reinterpret_cast<int64_t *>(buffer("mm_ple_ids", size_t(T) * 4));
        remap_ple_ids(ids, e, p, T, P ? config.vocab_size_per_layer_input : V,
                      config.effective_token_ids.at("image_token_id").get<int64_t>(), config.effective_token_ids.at("audio_token_id").get<int64_t>(),
                      config.effective_token_ids.at("video_token_id").get<int64_t>(), config.text_token_ids.at("pad_token_id").get<int64_t>(), stream);
        embed_ids = e;
        ple_ids = p;
    }
    embedding_scaled_bf16(weights.get("model.language_model.embed_tokens.weight"), embed_ids, x, T, V, H, stream);
    if (scatter) {
        for (auto &part : *scatter) {
            scatter_rows_bf16(part.src, part.positions, x, part.rows, T, H, stream);
        }
    }
    probe("text_s16.embed_tokens", x, {1, T, H});
    gemma4_bf16 *ple = nullptr;
    if (P) {
        size_t n = size_t(T) * L * P;
        auto identity = buffer("ple_identity", n), proj = buffer("ple_project", n), context = buffer("ple_context", n);
        ple = buffer("ple_combined", n);
        dense_embedding(weights.get("model.language_model.embed_tokens_per_layer.weight"), ple_ids, identity, T, config.vocab_size_per_layer_input, L * P, bf16_to_f32(f32_to_bf16(std::sqrt(float(P)))), stream);
        probe("text_s16.embed_tokens_per_layer", identity, {1, T, L * P});
        linear(x, weights.get("model.language_model.per_layer_model_projection.weight"), proj, T, L * P, H);
        probe("text_s16.per_layer_model_projection", proj, {1, T, L * P});
        dense_binary(proj, nullptr, proj, n, 2, 1 / std::sqrt(float(H)), stream);
        normalise(proj, weights.get("model.language_model.per_layer_projection_norm.weight"), context, T, L, P, config.rms_norm_eps);
        probe("text_s16.per_layer_projection_norm", context, {1, T, L, P});
        dense_binary(context, identity, ple, n, 3, float(1 / std::sqrt(2.0)), stream);
        probe("text_s16.ple_combined", ple, {1, T, L, P});
    }
    int active_rows = T, active_position = pos;
    const int first_shared = config.num_hidden_layers - config.num_kv_shared_layers;
    for (auto &s : config.layer_specs) {
        // Match official eager logits_to_keep=1: after the last KV producer,
        // remaining layers consume only the final query and its PLE row.
        if (!all_logits && active_rows > 1 && config.num_kv_shared_layers > 0 && s.layer_idx == first_shared) {
            x += size_t(active_rows - 1) * H;
            if (ple) {
                ple += size_t(active_rows - 1) * L * P;
            }
            active_position += active_rows - 1;
            active_rows = 1;
        }
        x = layer(s, x, ple, active_rows, active_position);
    }
    auto norm = buffer("final_norm", size_t(active_rows) * H);
    normalise(x, weights.get("model.language_model.norm.weight"), norm, active_rows, 1, H, config.rms_norm_eps);
    int rows = all_logits ? active_rows : 1;
    auto logits = buffer("logits", size_t(rows) * V);
    auto w = weights.get(config.tie_word_embeddings ? "model.language_model.embed_tokens.weight" : "lm_head.weight");
    linear(norm + (all_logits ? 0 : size_t(active_rows - 1) * H), w, logits, rows, V, H);
    probe("text_s16.logits_before_softcap", logits, {1, rows, V});
    if (diagnostic_logits_enabled) {
        auto before = buffer("diagnostic_before_softcap", V);
        runtime_check(gemma4MemcpyAsync(before, logits + size_t(rows - 1) * V,
                                       size_t(V) * 2, gemma4MemcpyDeviceToDevice, stream),
                      "offline pre-softcap snapshot");
    }
    if (config.final_logit_softcapping) {
        softcap_bf16(logits, logits, size_t(rows) * V, *config.final_logit_softcapping, stream);
    }
    probe("text_s16.logits_after_softcap", logits, {1, rows, V});
    kv_cache->finish_step(pos + T);
    position = pos + T;
    return logits;
}
} // namespace gemma4

#endif
