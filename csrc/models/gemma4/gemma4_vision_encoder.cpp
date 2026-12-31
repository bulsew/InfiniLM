#ifdef GEMMA4_WITH_METAX
#include "gemma4_vision_encoder.hpp"
#include "kernels/gemma4_dense_kernels.h"
#include "kernels/gemma4_vision_kernels.h"
#include <algorithm>
#include <cmath>
#include <mcblas/mcblas.h>
namespace gemma4 {
void vision_mask_softmax_chunk(float *, int, int, int, int, const int32_t *, gemma4Stream_t);
namespace {
void check(mcblasStatus_t s, const char *ctx) {
    if (s != MCBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("vision BLAS ") + ctx + " status=" + std::to_string(int(s)));
    }
}
} // namespace
Gemma4VisionEncoder::Gemma4VisionEncoder(const std::string &path) : config_(Gemma4Config::from_json(path)), pool_(make_memory_pool()), weights(config_, true) {
    // Create the BLAS handle lazily after the caller has initialized its GPU
    // context; metadata-only construction must not alter shared BLAS state.
    int D = config_.vision->head_dim;
    std::vector<float> inverse(D / 4);
    for (int j = 0; j < D / 4; ++j) {
        inverse[j] = 1.f / std::pow(float(config_.vision->rope_theta), float(2 * j) / float(D / 2));
    }
    rope_inv_freq_ = std::make_shared<DeviceBuffer>(inverse.size() * sizeof(float));
    runtime_check(gemma4MemcpyAsync(rope_inv_freq_->data, inverse.data(), rope_inv_freq_->bytes, gemma4MemcpyHostToDevice, nullptr), "vision FP32 inverse frequency upload");
    runtime_check(gemma4StreamSynchronize(nullptr), "frequency initialization");
}
Gemma4VisionEncoder::~Gemma4VisionEncoder() {
    gemma4StreamSynchronize(nullptr);
    if (blas_) {
        mcblasDestroy(static_cast<mcblasHandle_t>(blas_));
    }
}
void Gemma4VisionEncoder::enable_probes(bool on) {
    std::lock_guard<std::mutex> lock(mutex_);
    runtime_check(gemma4StreamSynchronize(nullptr), "vision probes release");
    probes_enabled = on;
    probe_buffers.clear();
    probe_shapes.clear();
}
void Gemma4VisionEncoder::probe(const std::string &name, const gemma4_bf16 *value, int rows, int dim, gemma4Stream_t stream) {
    if (!probes_enabled) {
        return;
    }
    auto b = std::make_shared<DeviceBuffer>(size_t(rows) * dim * 2);
    runtime_check(gemma4MemcpyAsync(b->data, value, b->bytes, gemma4MemcpyDeviceToDevice, stream), "vision diagnostic snapshot");
    probe_buffers[name] = b;
    probe_shapes[name] = {rows, dim};
}
void Gemma4VisionEncoder::linear(const gemma4_bf16 *x, gemma4_bf16 *y, gemma4_bf16 *scratch, const std::string &name, int T, int I, int O, bool clipped, gemma4Stream_t stream) {
    // scratch has room for a FP32 output followed by an optional BF16 input.
    // Keeping the regions disjoint also supports clipped non-wave-aligned heads.
    if (clipped) {
        auto clipped_input = scratch + size_t(T) * O * 2;
        clamp_0d_bf16(x, weights.get(name + ".input_min"), weights.get(name + ".input_max"), clipped_input, size_t(T) * I, stream);
        x = clipped_input;
    }
    runtime_check(gemma4StreamSynchronize(stream), "linear input dependency");
    const float one = 1.f, zero = 0.f;
    const bool wrapped = name.find("encoder.layers.") != std::string::npos;
    // HF flattens the image batch into the linear row dimension. Reproduce
    // that geometry while still encoding images sequentially: rows are
    // independent and duplicate rows only supply the reference launch shape.
    std::shared_ptr<DeviceBuffer> batch_input, batch_output;
    auto gemm_input = x;
    auto gemm_output = scratch;
    if (reference_batch_ > 1) {
        batch_input = std::make_shared<DeviceBuffer>(size_t(reference_batch_) * T * I * 2, pool_);
        batch_output = std::make_shared<DeviceBuffer>(size_t(reference_batch_) * T * O * 4, pool_);
        for (int b = 0; b < reference_batch_; ++b) {
            runtime_check(gemma4MemcpyAsync(batch_input->bf() + size_t(b) * T * I, x, size_t(T) * I * 2, gemma4MemcpyDeviceToDevice, stream), "reference image-batch linear input");
        }
        gemm_input = batch_input->bf();
        gemm_output = batch_output->bf();
    }
    check(mcblasGemmEx(static_cast<mcblasHandle_t>(blas_), MCBLAS_OP_T, MCBLAS_OP_N, O, T * reference_batch_, I, &one,
                       weights.get(name + (wrapped ? ".linear.weight" : ".weight")), MACA_R_16BF, I, gemm_input, MACA_R_16BF, I,
                       &zero, gemm_output, MACA_R_32F, O, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
          "FP32 vision linear");
    // Avoid the composite BF16-output BLAS epilogue, which faulted in repeated
    // device tests. Conversion and its RNE rounding are explicit device work.
    vision_cast_rows(reinterpret_cast<const float *>(gemm_output), y, T, O, O, O, stream);
    if (clipped) {
        clamp_0d_bf16(y, weights.get(name + ".output_min"), weights.get(name + ".output_max"), y, size_t(T) * O, stream);
    }
    probe(name, y, T, O, stream);
}
void Gemma4VisionEncoder::attention(const gemma4_bf16 *q, const gemma4_bf16 *k, const gemma4_bf16 *v, gemma4_bf16 *out, float *scores, const int32_t *positions, int N, gemma4Stream_t s, int reference_batch) {
    const auto &c = *config_.vision;
    int Q = c.num_attention_heads, K = c.num_key_value_heads, D = c.head_dim, G = Q / K;
    auto h = static_cast<mcblasHandle_t>(blas_);
    const float one = 1, zero = 0;
    // Flattening batch and heads in the reference materializes contiguous
    // head-major matrices when more than one image is present. For short
    // panels this layout selects a different SDK reduction implementation.
    const bool packed = reference_batch > 1 && N <= 1024;
    std::shared_ptr<DeviceBuffer> pq, pk, pv;
    if (packed) {
        auto pack = [&](const gemma4_bf16 *input, int heads) {
            auto b = std::make_shared<DeviceBuffer>(size_t(N) * heads * D * 2, pool_);
            for (int head = 0; head < heads; ++head) {
                runtime_check(mcMemcpy2DAsync(b->bf() + size_t(head) * N * D, size_t(D) * 2,
                                              input + head * D, size_t(heads) * D * 2, size_t(D) * 2, N, gemma4MemcpyDeviceToDevice, s),
                              "reference head-major batch layout");
            }
            return b;
        };
        pq = pack(q, Q);
        pk = std::make_shared<DeviceBuffer>(size_t(N) * K * D * 2, pool_);
        vision_pack_reference_key(k, pk->bf(), N, K, D, s);
        pv = pack(v, K);
        q = pq->bf();
        k = pk->bf();
        v = pv->bf();
        runtime_check(gemma4StreamSynchronize(s), "packed attention input dependency");
    }
    const int qstride = packed ? D : Q * D, kstride = packed ? D : K * D;
    // Keep a single FP32 query panel. Its unused capacity holds zero-padded,
    // packed BF16 probabilities in place. The auxiliary region is shared by
    // the QK producer and the PV outputs; no separate probability buffer exists.
    auto aux = reinterpret_cast<gemma4_bf16 *>(scores + size_t(kVisionQueryChunkSize) * N);
    if (packed) {
        const int replicas = Q * reference_batch;
        DeviceBuffer left(size_t(replicas) * N * D * 2, pool_), right(left.bytes, pool_);
        auto duplicate = [&](const gemma4_bf16 *input, gemma4_bf16 *dest, size_t elements) {
            for (int b = 0; b < replicas; ++b) {
                runtime_check(gemma4MemcpyAsync(dest + size_t(b) * elements, input, elements * 2, gemma4MemcpyDeviceToDevice, s), "physical reference batch operands");
            }
        };
        for (int off = 0; off < N; off += kVisionQueryChunkSize) {
            int T = std::min(kVisionQueryChunkSize, N - off);
            for (int head = 0; head < Q; ++head) {
                int kh = head / G;
                duplicate(k + size_t(kh) * N * D, left.bf(), size_t(N) * D);
                duplicate(q + size_t(head) * N * D, right.bf(), size_t(N) * D);
                runtime_check(gemma4StreamSynchronize(s), "physical batch QK inputs");
                check(mcblasGemmStridedBatchedEx(h, MCBLAS_OP_N, MCBLAS_OP_N, N, N, D, &one,
                                                 left.data, MACA_R_16BF, N, int64_t(N) * D, right.data, MACA_R_16BF, D, int64_t(N) * D,
                                                 &zero, aux, MACA_R_16BF, N, int64_t(N) * N, replicas, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT_TENSOR_OP),
                      "physical reference QK");
                runtime_check(mcMemcpy2DAsync(scores, size_t(N) * 4, aux + size_t(off) * N, size_t(N) * 2, size_t(N) * 2, T, gemma4MemcpyDeviceToDevice, s), "reference QK panel rows");
                vision_expand_scores(scores, T, N, s);
                vision_mask_softmax_chunk(scores, 1, T, N, off, positions, s);
                auto probs = reinterpret_cast<gemma4_bf16 *>(scores);
                vision_pack_probs(probs, T, N, s);
                runtime_check(gemma4MemsetAsync(aux, 0, size_t(replicas) * N * N * 2, s), "physical probability query padding");
                for (int b = 0; b < replicas; ++b) {
                    runtime_check(gemma4MemcpyAsync(aux + size_t(b) * N * N, probs, size_t(T) * N * 2, gemma4MemcpyDeviceToDevice, s), "physical probability batch");
                }
                duplicate(v + size_t(kh) * N * D, left.bf(), size_t(N) * D);
                runtime_check(gemma4StreamSynchronize(s), "physical batch PV inputs");
                check(mcblasGemmStridedBatchedEx(h, MCBLAS_OP_N, MCBLAS_OP_N, D, N, N, &one,
                                                 left.data, MACA_R_16BF, D, int64_t(N) * D, aux, MACA_R_16BF, N, int64_t(N) * N,
                                                 &zero, right.data, MACA_R_16BF, D, int64_t(N) * D, replicas, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT_TENSOR_OP),
                      "physical reference PV");
                runtime_check(mcMemcpy2DAsync(out + size_t(off) * Q * D + head * D, size_t(Q) * D * 2,
                                              right.data, size_t(D) * 2, size_t(D) * 2, T, gemma4MemcpyDeviceToDevice, s),
                              "reference physical batch output");
            }
        }
        runtime_check(gemma4StreamSynchronize(s), "physical reference batch complete");
        return;
    }
    for (int off = 0; off < N; off += kVisionQueryChunkSize) {
        int T = std::min(kVisionQueryChunkSize, N - off);
        for (int head = 0; head < Q; ++head) {
            int kh = head / G;
            const auto qh = q + (packed ? size_t(head) * N * D : head * D);
            const auto khp = k + (packed ? size_t(kh) * N * D : kh * D);
            const auto vh = v + (packed ? size_t(kh) * N * D : kh * D);
            if (D % kMetaXWavefrontSize) {
                runtime_check(gemma4StreamSynchronize(s), "QK input dependency");
            }
            if (N <= 2048 && D % kMetaXWavefrontSize == 0) {
                // The SDK narrow-query path changes BF16 tie rounding. Keep
                // its full-query geometry and tile only keys in this case.
                for (int key = 0; key < N; key += kVisionQueryChunkSize) {
                    int M = std::min(kVisionQueryChunkSize, N - key);
                    check(mcblasGemmStridedBatchedEx(h, MCBLAS_OP_T, MCBLAS_OP_N, M, N, D, &one,
                                                     khp + size_t(key) * kstride, MACA_R_16BF, kstride, 0, qh, MACA_R_16BF, qstride, 0,
                                                     &zero, aux, MACA_R_16BF, M, int64_t(M) * N, 1, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
                          "QK key panel");
                    runtime_check(mcMemcpy2DAsync(reinterpret_cast<gemma4_bf16 *>(scores) + key, size_t(N) * 4,
                                                  aux + size_t(off) * M, size_t(M) * 2, size_t(M) * 2, T, gemma4MemcpyDeviceToDevice, s),
                                  "QK selected query rows");
                }
            } else {
                check(mcblasGemmStridedBatchedEx(h, MCBLAS_OP_T, MCBLAS_OP_N, N, T, D, &one,
                                                 khp, MACA_R_16BF, kstride, 0, qh + size_t(off) * qstride, MACA_R_16BF, qstride, 0,
                                                 &zero, scores, D % kMetaXWavefrontSize ? MACA_R_32F : MACA_R_16BF,
                                                 D % kMetaXWavefrontSize ? N : 2 * N, int64_t(T) * (D % kMetaXWavefrontSize ? N : 2 * N),
                                                 1, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
                      "QK query panel");
                if (D % kMetaXWavefrontSize) {
                    runtime_check(gemma4StreamSynchronize(s), "non-wave-aligned QK completion");
                }
            }
            auto capture_scores = [&](const std::string &kind) {
                if (!probes_enabled || probe_layer_ != 0 || head != 0) {
                    return;
                }
                auto name = "vision." + kind + "_" + std::to_string(off);
                auto b = std::make_shared<DeviceBuffer>(size_t(T) * N * 2);
                runtime_check(mcMemcpy2DAsync(b->data, size_t(N) * 2, scores, size_t(N) * 4, size_t(N) * 2, T, gemma4MemcpyDeviceToDevice, s), "vision score diagnostic snapshot");
                probe_buffers[name] = b;
                probe_shapes[name] = {T, N};
            };
            if (D % kMetaXWavefrontSize == 0) {
                capture_scores("qk");
            }
            if (D % kMetaXWavefrontSize == 0) {
                vision_expand_scores(scores, T, N, s);
            }
            vision_mask_softmax_chunk(scores, 1, T, N, off, positions, s);
            capture_scores("probs");
            auto probs = reinterpret_cast<gemma4_bf16 *>(scores);
            if (D % kMetaXWavefrontSize) {
                // Non-wave-aligned heads use a single actual query panel.
                // No duplicate output batches or padded query columns.
                runtime_check(gemma4StreamSynchronize(s), "PV input dependency");
                check(mcblasGemmStridedBatchedEx(h, MCBLAS_OP_N, MCBLAS_OP_N, D, T, N, &one,
                                                 vh, MACA_R_16BF, kstride, 0, probs, MACA_R_16BF, 2 * N, int64_t(T) * 2 * N,
                                                 &zero, aux, MACA_R_32F, D, int64_t(T) * D, 1, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
                      "PV actual query panel");
                runtime_check(gemma4StreamSynchronize(s), "PV panel completion");
                vision_cast_rows(reinterpret_cast<const float *>(aux), out + size_t(off) * Q * D + head * D, T, D, D, Q * D, s);
            } else {
                const int padded_queries = reference_batch > 1 && N <= 1024 ? N : kVisionBlasQueryPadding;
                vision_pack_probs(probs, T, N, s);
                runtime_check(gemma4MemsetAsync(probs + size_t(T) * N, 0, size_t(padded_queries - T) * N * 2, s), "zero padded BLAS query columns");
                // A fixed query width and the reference batch cardinality prevent
                // SDK narrow-batch reduction changes. Inputs are broadcast with
                // zero strides; outputs are disjoint, and only the first is used.
                check(mcblasGemmStridedBatchedEx(h, MCBLAS_OP_N, MCBLAS_OP_N, D, padded_queries, N, &one,
                                                 vh, MACA_R_16BF, kstride, 0, probs, MACA_R_16BF, N, 0, &zero, aux, MACA_R_16BF, D,
                                                 int64_t(padded_queries) * D, Q * reference_batch, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
                      "PV stable batch geometry");
                if (D % kMetaXWavefrontSize) {
                    runtime_check(gemma4StreamSynchronize(s), "non-wave-aligned PV completion");
                }
            }
            if (D % kMetaXWavefrontSize == 0) {
                runtime_check(mcMemcpy2DAsync(out + size_t(off) * Q * D + head * D, size_t(Q) * D * 2,
                                              aux, size_t(D) * 2, size_t(D) * 2, T, gemma4MemcpyDeviceToDevice, s),
                              "PV valid output rows");
            }
        }
    }
}
void Gemma4VisionEncoder::encode(const float *pixels, const int32_t *positions, gemma4_bf16 *out, int N, int width, int height, gemma4Stream_t s, gemma4_bf16 *tower, int reference_batch) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto &c = *config_.vision;
    int H = c.hidden_size, D = c.head_dim, Q = c.num_attention_heads, K = c.num_key_value_heads, F = c.intermediate_size, p = c.pooling_kernel_size;
    if (reference_batch < 1 || reference_batch > 16 || !pixels || !positions || !out || N < 1 || N > 100000 || width < 1 || height < 1 || width % p || height % p || N % (p * p) || int64_t(width) * height > N || width > c.position_embedding_size || height > c.position_embedding_size) {
        throw std::runtime_error("invalid vision patch geometry: require complete pooling cells and bounded coordinates");
    }
    weights.assert_all_resident_on_metax0();
    reference_batch_ = reference_batch;
    int L = (width / p) * (height / p), I = 3 * c.patch_size * c.patch_size;
    if (!blas_) {
        mcblasHandle_t created{};
        check(mcblasCreate(&created), "recreate released BLAS handle");
        blas_ = created;
    }
    auto h = static_cast<mcblasHandle_t>(blas_);
    check(mcblasSetStream(h, s), "stream");
    check(mcblasSetPointerMode(h, MCBLAS_POINTER_MODE_HOST), "scalars");
    // A single scoped activation set is reused by every layer. No per-layer
    // cached allocations survive this call. Pool trimming is explicit.
    auto alloc = [&](size_t n) { return std::make_shared<DeviceBuffer>(n, pool_); };
    size_t workspace = size_t(kVisionQueryChunkSize) * N * 4 + std::max({size_t(kVisionQueryChunkSize) * N * 2, size_t(Q) * reference_batch * kVisionBlasQueryPadding * D * 2, reference_batch > 1 && N <= 1024 ? size_t(Q) * reference_batch * N * N * 2 : size_t(0)});
    size_t attention_peak = workspace + (reference_batch > 1 && N <= 1024 ? size_t(N) * (Q + 2 * K + 2 * Q * reference_batch) * D * 2 : 0);
    if (attention_peak + kVisionBlasWorkspaceBytes >= 150 * size_t(1024) * 1024) {
        throw std::invalid_argument("reference image batch exceeds bounded attention workspace");
    }
    peak_workspace_bytes_ = std::max(peak_workspace_bytes_, attention_peak);
    auto blas_workspace = alloc(kVisionBlasWorkspaceBytes);
    check(mcblasSetWorkspace(h, blas_workspace->data, blas_workspace->bytes), "bounded pooled BLAS workspace");
    auto scores = alloc(workspace), input = alloc(size_t(N) * I * 2), x = alloc(size_t(N) * H * 2), norm = alloc(size_t(N) * H * 2), tmp = alloc(size_t(N) * H * 2);
    auto q = alloc(size_t(N) * Q * D * 2), k = alloc(size_t(N) * K * D * 2), v = alloc(size_t(N) * K * D * 2), qr = alloc(q->bytes), kr = alloc(k->bytes), a = alloc(q->bytes);
    auto gate = alloc(size_t(N) * F * 2), up = alloc(gate->bytes), scratch = alloc(size_t(N) * std::max({H, F, Q * D, K * D, I, config_.hidden_size}) * 6);
    auto map = alloc(size_t(L) * p * p * sizeof(int32_t)), pooled = alloc(size_t(L) * H * 4), standard = alloc(size_t(L) * H * 2), pnorm = alloc(standard->bytes);
    try {
        vision_pixels(pixels, input->bf(), size_t(N) * I, s);
        linear(input->bf(), x->bf(), scratch->bf(), "model.vision_tower.patch_embedder.input_proj", N, I, H, false, s);
        vision_position(x->bf(), weights.get("model.vision_tower.patch_embedder.position_embedding_table"), positions, N, H, c.position_embedding_size, s);
        for (int layer = 0; layer < c.num_hidden_layers; ++layer) {
            probe_layer_ = layer;
            auto n = "model.vision_tower.encoder.layers." + std::to_string(layer) + ".";
            rmsnorm_bf16(x->bf(), weights.get(n + "input_layernorm.weight"), norm->bf(), N, H, c.rms_norm_eps, s, true);
            linear(norm->bf(), q->bf(), scratch->bf(), n + "self_attn.q_proj", N, H, Q * D, c.use_clipped_linears, s);
            linear(norm->bf(), k->bf(), scratch->bf(), n + "self_attn.k_proj", N, H, K * D, c.use_clipped_linears, s);
            linear(norm->bf(), v->bf(), scratch->bf(), n + "self_attn.v_proj", N, H, K * D, c.use_clipped_linears, s);
            rmsnorm_bf16(q->bf(), weights.get(n + "self_attn.q_norm.weight"), q->bf(), N * Q, D, c.rms_norm_eps, s, true);
            rmsnorm_bf16(k->bf(), weights.get(n + "self_attn.k_norm.weight"), k->bf(), N * K, D, c.rms_norm_eps, s, true);
            rmsnorm_bf16(v->bf(), nullptr, v->bf(), N * K, D, c.rms_norm_eps, s, true);
            vision_rope(q->bf(), qr->bf(), positions, N, Q, D, static_cast<const float *>(rope_inv_freq_->data), s);
            vision_rope(k->bf(), kr->bf(), positions, N, K, D, static_cast<const float *>(rope_inv_freq_->data), s);
            probe(n + "rope_q", qr->bf(), N, Q * D, s);
            probe(n + "rope_k", kr->bf(), N, K * D, s);
            probe(n + "v_norm", v->bf(), N, K * D, s);
            probe(n + "self_attn.q_norm", q->bf(), N, Q * D, s);
            probe(n + "self_attn.k_norm", k->bf(), N, K * D, s);
            attention(qr->bf(), kr->bf(), v->bf(), a->bf(), static_cast<float *>(scores->data), positions, N, s, reference_batch);
            probe(n + "self_attn.attn_out", a->bf(), N, Q * D, s);
            linear(a->bf(), tmp->bf(), scratch->bf(), n + "self_attn.o_proj", N, Q * D, H, c.use_clipped_linears, s);
            rmsnorm_bf16(tmp->bf(), weights.get(n + "post_attention_layernorm.weight"), tmp->bf(), N, H, c.rms_norm_eps, s, true);
            dense_binary(x->bf(), tmp->bf(), x->bf(), size_t(N) * H, 0, 1, s);
            runtime_check(gemma4StreamSynchronize(s), "residual dependency");
            rmsnorm_bf16(x->bf(), weights.get(n + "pre_feedforward_layernorm.weight"), norm->bf(), N, H, c.rms_norm_eps, s, true);
            linear(norm->bf(), gate->bf(), scratch->bf(), n + "mlp.gate_proj", N, H, F, c.use_clipped_linears, s);
            linear(norm->bf(), up->bf(), scratch->bf(), n + "mlp.up_proj", N, H, F, c.use_clipped_linears, s);
            dense_geglu(gate->bf(), up->bf(), gate->bf(), size_t(N) * F, s);
            runtime_check(gemma4StreamSynchronize(s), "GELU dependency");
            linear(gate->bf(), tmp->bf(), scratch->bf(), n + "mlp.down_proj", N, F, H, c.use_clipped_linears, s);
            rmsnorm_bf16(tmp->bf(), weights.get(n + "post_feedforward_layernorm.weight"), tmp->bf(), N, H, c.rms_norm_eps, s, true);
            dense_binary(x->bf(), tmp->bf(), x->bf(), size_t(N) * H, 0, 1, s);
            runtime_check(gemma4StreamSynchronize(s), "residual dependency");
        }
        runtime_check(gemma4MemsetAsync(map->data, 255, map->bytes, s), "pool index init");
        vision_pool_map(positions, static_cast<int32_t *>(map->data), N, width, L, p, s);
        vision_pool(x->bf(), static_cast<int32_t *>(map->data), static_cast<float *>(pooled->data), L, H, p, s);
        vision_standardize(static_cast<float *>(pooled->data), c.standardize ? weights.get("model.vision_tower.std_bias") : nullptr,
                           c.standardize ? weights.get("model.vision_tower.std_scale") : nullptr, standard->bf(), size_t(L) * H, H, s);
        probe("model.vision_tower.standardized", standard->bf(), L, H, s);
        if (tower) {
            runtime_check(gemma4MemcpyAsync(tower, standard->data, standard->bytes, gemma4MemcpyDeviceToDevice, s), "tower output");
        }
        rmsnorm_bf16(standard->bf(), nullptr, pnorm->bf(), L, H, c.rms_norm_eps, s, true);
        linear(pnorm->bf(), out, scratch->bf(), "model.embed_vision.embedding_projection", L, H, config_.hidden_size, false, s);
        runtime_check(gemma4StreamSynchronize(s), "vision complete");
    } catch (...) {
        gemma4StreamSynchronize(s);
        throw;
    }
}
void Gemma4VisionEncoder::attention_probe(const gemma4_bf16 *q, const gemma4_bf16 *k, const gemma4_bf16 *v, gemma4_bf16 *out, const int32_t *p, int N, gemma4Stream_t s) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (N < 1 || N > 100000) {
        throw std::runtime_error("invalid vision attention size");
    }
    if (!blas_) {
        mcblasHandle_t created{};
        check(mcblasCreate(&created), "recreate probe BLAS handle");
        blas_ = created;
    }
    check(mcblasSetStream(static_cast<mcblasHandle_t>(blas_), s), "stream");
    size_t n = size_t(kVisionQueryChunkSize) * N * 4 + std::max(size_t(kVisionQueryChunkSize) * N * 2, size_t(config_.vision->num_attention_heads) * kVisionBlasQueryPadding * config_.vision->head_dim * 2);
    peak_workspace_bytes_ = std::max(peak_workspace_bytes_, n);
    DeviceBuffer b(n, pool_);
    DeviceBuffer blas_workspace(kVisionBlasWorkspaceBytes, pool_);
    check(mcblasSetWorkspace(static_cast<mcblasHandle_t>(blas_), blas_workspace.data, blas_workspace.bytes), "probe pooled BLAS workspace");
    try {
        attention(q, k, v, out, static_cast<float *>(b.data), p, N, s);
        runtime_check(gemma4StreamSynchronize(s), "attention probe");
    } catch (...) {
        gemma4StreamSynchronize(s);
        throw;
    }
}
nlohmann::json Gemma4VisionEncoder::audit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {{"weights", weights.audit()}, {"diagnostic_probe_buffers", probe_buffers.size()}, {"rope_frequency_device_bytes", rope_inv_freq_->bytes}, {"pool", pool_stats_json(pool_->stats())}, {"peak_workspace_bytes", peak_workspace_bytes_}, {"query_chunk_size", kVisionQueryChunkSize}, {"head_group_size", kVisionHeadGroupSize}, {"pv_query_padding", config_.vision->head_dim % kMetaXWavefrontSize ? kVisionQueryChunkSize : kVisionBlasQueryPadding}, {"reference_image_batch", reference_batch_}, {"linear_row_multiplier", reference_batch_}, {"pv_batch_replicas", config_.vision->head_dim % kMetaXWavefrontSize ? 1 : config_.vision->num_attention_heads * reference_batch_}, {"separate_probs_bytes", 0}, {"kv_expansion_bytes", 0}, {"blas_workspace_bytes", kVisionBlasWorkspaceBytes}, {"peak_total_attention_workspace_bytes", peak_workspace_bytes_ + kVisionBlasWorkspaceBytes}, {"compute_type", "MCBLAS_COMPUTE_32F"}, {"strideA", 0}, {"blas_stream_fences", true}, {"linear_fp32_outputs", true}, {"attention_fp32_outputs", config_.vision->head_dim % kMetaXWavefrontSize != 0}, {"vision_kernel_completion_fences", true}};
}
nlohmann::json Gemma4VisionEncoder::trim_memory() {
    std::lock_guard<std::mutex> lock(mutex_);
    runtime_check(gemma4StreamSynchronize(nullptr), "vision trim drain");
    // The SDK can retain descriptor pointers into an externally supplied
    // workspace. Destroy its handle BEFORE returning those bytes to the driver.
    // A subsequent encode recreates the handle before binding a new workspace.
    if (blas_) {
        check(mcblasDestroy(static_cast<mcblasHandle_t>(blas_)), "release borrowed BLAS workspace state");
        blas_ = nullptr;
    }
    pool_->trimMemory();
    return pool_stats_json(pool_->stats());
}
} // namespace gemma4
#endif
