#ifdef GEMMA4_WITH_METAX
#include "gemma4_eager_attention.hpp"
#include "kernels/gemma4_attention_kernels.h"
#include <mcblas/mcblas.h>
#include <algorithm>
#include <limits>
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
    if (blas_) { mcblasDestroy(static_cast<mcblasHandle_t>(blas_)); }
}
void Gemma4EagerAttention::release_workspace() { scores_.reset(); }
void Gemma4EagerAttention::reserve_workspace(size_t bytes, gemma4Stream_t stream) {
    if(!scores_||scores_->bytes<bytes) {
        runtime_check(gemma4StreamSynchronize(stream), "resize attention workspace");
        scores_.reset();
        scores_=std::make_shared<DeviceBuffer>(bytes,memory_pool_);
        peak_bytes_=std::max(peak_bytes_,bytes);
    }
}
void Gemma4EagerAttention::run(const gemma4_bf16 *q, const gemma4_bf16 *k, const gemma4_bf16 *v,
                             gemma4_bf16 *out, int T, int S, int Q, int K, int D,
                             int q_start_pos, int kv_start_pos, int window, float scale,
                             gemma4Stream_t stream, const int32_t *positions,
                             const int32_t *image_groups, bool unchunked) {
    if (!q || !k || !v || !out || T < 1 || S < 1 || Q < 1 || K < 1 || Q % K ||
        D < 1 || q_start_pos < 0 || kv_start_pos < 0 || window < 0 ||
        size_t(Q) * D > std::numeric_limits<int>::max() ||
        size_t(Q) * T > std::numeric_limits<int>::max() ||
        size_t(S) > std::numeric_limits<size_t>::max() / Q / T / sizeof(float)) {
        throw std::runtime_error("invalid attention geometry/positions");
    }
    // Reserved for the future image mask contract. Reject until its semantics
    // are implemented, rather than silently applying a text-only mask.
    if (image_groups) { throw std::runtime_error("image group attention is not implemented"); }
    const int bq = unchunked ? T : std::min(kQueryChunkSize, T), G = Q / K;
    const size_t bytes = size_t(Q) * bq * S * sizeof(float);
    reserve_workspace(bytes, stream);
    auto handle = static_cast<mcblasHandle_t>(blas_);
    blas_check(mcblasSetStream(handle, stream), "set stream");
    blas_check(mcblasSetPointerMode(handle, MCBLAS_POINTER_MODE_HOST), "host scalars");
    const float zero = 0.0f, one = 1.0f;
    auto scores = static_cast<float *>(scores_->data);
    for (int q_off = 0; q_off < T; q_off += bq) {
        const int cur_bq = std::min(bq, T - q_off);
        // The materialized reference retains all Q*T*S scores until its
        // single full-row softmax. Use fixed BLAS panels in both modes to
        // hold the vendor reduction schedule constant; paneling does not
        // discard/reuse any part of the reference's full score matrix.
        for (int p_off = 0; p_off < cur_bq; p_off += kQueryChunkSize) {
            const int p_rows = std::min(kQueryChunkSize, cur_bq - p_off);
            for (int kv_h = 0; kv_h < K; ++kv_h) {
                blas_check(mcblasGemmStridedBatchedEx(handle, MCBLAS_OP_T, MCBLAS_OP_N,
                    S, p_rows, D, &scale, k + kv_h * D, MACA_R_16BF, K * D, 0,
                    q + size_t(q_off + p_off) * Q * D + kv_h * G * D, MACA_R_16BF, Q * D, D,
                    &zero, scores + (size_t(kv_h * G) * cur_bq + p_off) * S, MACA_R_32F, S,
                    int64_t(cur_bq) * S, G, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT), "QK grouped");
            }
        }
        attention_mask_softmax(scores, Q, cur_bq, S, q_start_pos + q_off,
                               kv_start_pos, window, positions, stream);
        // A row now contains S BF16 probabilities in its first half. The
        // untouched second half is padding, so ld(P)=2*S BF16 elements.
        auto probs = reinterpret_cast<gemma4_bf16 *>(scores);
        // Keep PV panel width identical in both modes: MACA changes its
        // accumulation schedule with n, even for explicitly selected algos.
        // The unchunked reference still materializes Q*T*S FP32 scores and
        // runs one full-size softmax; its BLAS producers/consumers use fixed panels.
        for (int p_off = 0; p_off < cur_bq; p_off += kQueryChunkSize) {
            const int p_rows = std::min(kQueryChunkSize, cur_bq - p_off);
            for (int kv_h = 0; kv_h < K; ++kv_h) {
                blas_check(mcblasGemmStridedBatchedEx(handle, MCBLAS_OP_N, MCBLAS_OP_N,
                    D, p_rows, S, &one, v + kv_h * D, MACA_R_16BF, K * D, 0,
                    probs + (size_t(kv_h * G) * cur_bq + p_off) * 2 * S, MACA_R_16BF, 2 * S,
                    int64_t(cur_bq) * 2 * S, &zero,
                    out + size_t(q_off + p_off) * Q * D + kv_h * G * D, MACA_R_16BF, Q * D, D,
                    G, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT), "PV grouped");
            }
        }
    }
}
nlohmann::json Gemma4EagerAttention::audit() const {
    return {{"workspace_ptr", scores_ ? reinterpret_cast<uintptr_t>(scores_->data) : 0}, {"workspace_bytes", scores_ ? scores_->bytes : 0}, {"peak_workspace_bytes", peak_bytes_},
            {"query_chunk_size", kQueryChunkSize}, {"zero_copy_gqa", true},
            {"kv_expansion_bytes", 0}, {"separate_probs_bytes", 0}, {"workspace_allocations", scores_ ? 1 : 0}};
}
} // namespace gemma4
#endif
