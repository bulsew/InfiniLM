#ifdef GEMMA4_WITH_METAX
#include "gemma4_eager_attention.hpp"
#include "kernels/gemma4_attention_kernels.h"
#include "kernels/gemma4_vision_kernels.h"
#include <algorithm>
#include <limits>
#include <mcblas/mcblas.h>
namespace gemma4 {
namespace {
void blas_check(mcblasStatus_t status, const char *ctx) {
    if (status != MCBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Gemma4 attention BLAS error: ") + ctx + " status=" + std::to_string(int(status)));
    }
}
} // namespace
Gemma4EagerAttention::Gemma4EagerAttention(std::shared_ptr<MemoryPool> allocator) : memory_pool_(allocator ? allocator : make_memory_pool()) {
    mcblasHandle_t h{};
    blas_check(mcblasCreate(&h), "create");
    blas_ = h;
}
Gemma4EagerAttention::~Gemma4EagerAttention() {
    if (blas_) {
        mcblasDestroy(static_cast<mcblasHandle_t>(blas_));
    }
}
void Gemma4EagerAttention::release_workspace() { scores_.reset(); }
void Gemma4EagerAttention::reserve_workspace(size_t bytes, gemma4Stream_t stream) {
    if (!scores_ || scores_->bytes < bytes) {
        runtime_check(gemma4StreamSynchronize(stream), "resize attention workspace");
        scores_.reset();
        scores_ = std::make_shared<DeviceBuffer>(bytes, memory_pool_);
        peak_bytes_ = std::max(peak_bytes_, bytes);
    }
}
void *Gemma4EagerAttention::reserve_auxiliary_workspace(size_t score_prefix, size_t bytes, gemma4Stream_t stream) {
    if (score_prefix > std::numeric_limits<size_t>::max() - 255) throw std::invalid_argument("attention prefix overflow");
    size_t offset = (score_prefix + 255) & ~size_t(255);
    if (bytes > std::numeric_limits<size_t>::max() - offset) throw std::invalid_argument("attention auxiliary overflow");
    reserve_workspace(offset + bytes, stream);
    return static_cast<unsigned char *>(scores_->data) + offset;
}
void Gemma4EagerAttention::run(const gemma4_bf16 *q, const gemma4_bf16 *k, const gemma4_bf16 *v,
                               gemma4_bf16 *out, int T, int S, int Q, int K, int D,
                               int q_start_pos, int kv_start_pos, int window, float scale,
                               gemma4Stream_t stream, const int32_t *positions,
                               const int32_t *image_groups, bool unchunked) {
    if (!q || !k || !v || !out || T < 1 || S < 1 || Q < 1 || K < 1 || Q % K || D < 1 || q_start_pos < 0 || kv_start_pos < 0 || window < 0 || size_t(Q) * D > std::numeric_limits<int>::max() || size_t(Q) * T > std::numeric_limits<int>::max() || size_t(S) > std::numeric_limits<size_t>::max() / Q / T / sizeof(float)) {
        throw std::runtime_error("invalid attention geometry/positions");
    }
    // Group overlays apply only to sliding layers; global layers stay causal.
    const int bq = unchunked ? T : std::min(kQueryChunkSize, T), G = Q / K;
    const size_t bytes = size_t(Q) * bq * S * sizeof(float);
    reserve_workspace(bytes, stream);
    auto handle = static_cast<mcblasHandle_t>(blas_);
    blas_check(mcblasSetStream(handle, stream), "set stream");
    blas_check(mcblasSetPointerMode(handle, MCBLAS_POINTER_MODE_HOST), "host scalars");
    const float zero = 0.0f, one = 1.0f;
    auto scores = static_cast<float *>(scores_->data);
    const int panel_capacity = std::min(kQueryChunkSize, T);
    for (int q_off = 0; q_off < T; q_off += bq) {
        const int rows = std::min(bq, T - q_off);
        // The full reference retains every QK panel before consuming any of
        // them. Panel-major storage gives each BLAS call exactly the same
        // leading dimensions and strides as the bounded production path.
        for (int off = 0; off < rows; off += kQueryChunkSize) {
            int count = std::min(kQueryChunkSize, rows - off);
            auto panel = scores + size_t(Q) * off * S;
            for (int kh = 0; kh < K; ++kh) {
                void *dest = T == 1 ? static_cast<void *>(reinterpret_cast<gemma4_bf16 *>(panel) + size_t(kh * G) * count * S) : static_cast<void *>(panel + size_t(kh * G) * count * S);
                blas_check(mcblasGemmStridedBatchedEx(handle, MCBLAS_OP_T, MCBLAS_OP_N,
                                                      S, count, D, &scale, k + kh * D, MACA_R_16BF, K * D, 0,
                                                      q + size_t(q_off + off) * Q * D + kh * G * D, MACA_R_16BF, T == 1 ? D : Q * D, D,
                                                      &zero, dest, T == 1 ? MACA_R_16BF : MACA_R_32F, S, int64_t(count) * S, G,
                                                      MCBLAS_COMPUTE_32F, T == 1 ? MCBLAS_GEMM_DEFAULT_TENSOR_OP : MCBLAS_GEMM_DEFAULT),
                           "QK grouped");
            }
        }
        for (int off = 0; off < rows; off += kQueryChunkSize) {
            int count = std::min(kQueryChunkSize, rows - off);
            auto panel = scores + size_t(Q) * off * S;
            const bool compact = S >= D || T == 1;
            const bool padded = compact && T > kQueryChunkSize && count < kQueryChunkSize;
            // The final short panel may reuse an already consumed first
            // panel. All full-reference QK scores were produced above.
            if (padded && off) {
                runtime_check(gemma4MemcpyAsync(scores, panel, size_t(Q) * count * S * 4, gemma4MemcpyDeviceToDevice, stream), "relocate final materialized panel");
                panel = scores;
            }
            if (T == 1) {
                attention_expand_packed_scores(panel, Q * count, S, stream);
            }
            attention_mask_softmax(panel, Q, count, S, q_start_pos + q_off + off, kv_start_pos, window, positions, stream, image_groups);
            auto probs = reinterpret_cast<gemma4_bf16 *>(panel);
            if (compact) {
                vision_pack_probs(probs, Q * count, S, stream);
            }
            int pv_rows = padded ? panel_capacity : count;
            auto pv = T == 1 ? out : (compact ? probs + size_t(Q) * count * S : out + size_t(q_off + off) * Q * D);
            auto p = probs;
            if (padded) {
                p = probs + size_t(Q) * panel_capacity * S;
                runtime_check(gemma4MemsetAsync(p, 0, size_t(Q) * pv_rows * S * 2, stream), "PV tail query padding");
                for (int head = 0; head < Q; ++head) {
                    runtime_check(gemma4MemcpyAsync(p + size_t(head) * pv_rows * S, probs + size_t(head) * count * S, size_t(count) * S * 2, gemma4MemcpyDeviceToDevice, stream), "PV tail probabilities");
                }
                pv = probs;
            }
            for (int kh = 0; kh < K; ++kh) {
                blas_check(mcblasGemmStridedBatchedEx(handle, MCBLAS_OP_N, MCBLAS_OP_N,
                                                      D, pv_rows, S, &one, v + kh * D, MACA_R_16BF, K * D, 0,
                                                      p + size_t(kh * G) * pv_rows * (compact ? S : 2 * S), MACA_R_16BF, compact ? S : 2 * S,
                                                      int64_t(pv_rows) * (compact ? S : 2 * S), &zero,
                                                      compact ? pv + size_t(kh * G) * pv_rows * D : out + size_t(q_off + off) * Q * D + kh * G * D,
                                                      MACA_R_16BF, compact ? D : Q * D, compact ? int64_t(pv_rows) * D : D,
                                                      G, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT_TENSOR_OP),
                           "PV grouped");
            }
            if (compact && T != 1) {
                for (int head = 0; head < Q; ++head) {
                    runtime_check(mcMemcpy2DAsync(out + size_t(q_off + off) * Q * D + head * D, size_t(Q) * D * 2,
                                                  pv + size_t(head) * pv_rows * D, size_t(D) * 2, size_t(D) * 2, count, gemma4MemcpyDeviceToDevice, stream),
                                  "contiguous reference PV rows");
                }
            }
        }
    }
}
nlohmann::json Gemma4EagerAttention::audit() const {
    return {{"workspace_ptr", scores_ ? reinterpret_cast<uintptr_t>(scores_->data) : 0}, {"workspace_bytes", scores_ ? scores_->bytes : 0}, {"peak_workspace_bytes", peak_bytes_}, {"query_chunk_size", kQueryChunkSize}, {"zero_copy_gqa", true}, {"kv_expansion_bytes", 0}, {"separate_probs_bytes", 0}, {"workspace_allocations", scores_ ? 1 : 0}};
}
} // namespace gemma4
#endif
