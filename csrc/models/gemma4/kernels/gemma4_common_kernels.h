#pragma once

#include "gemma4_maca_compat.h"
#include <cstddef>
#include <cstdint>

namespace gemma4 {
// Caller owns contiguous device buffers, their extents and their lifetime until
// stream completion. Elementwise calls support x == y. No allocation or copies.
void softcap_bf16(const gemma4_bf16 *x, gemma4_bf16 *y, std::size_t n,
                  float cap, gemma4Stream_t stream);
void softcap_f32(const float *x, float *y, std::size_t n,
                 float cap, gemma4Stream_t stream);
// Bounds are optional device pointers to BF16 0-D tensors (one element).
void clamp_0d_bf16(const gemma4_bf16 *x, const gemma4_bf16 *d_min,
                   const gemma4_bf16 *d_max, gemma4_bf16 *y,
                   std::size_t n, gemma4Stream_t stream);
// weight == nullptr selects the parameter-free variant; no +1 offset.
// vision_reduction_order selects the installed MACA FP32 MeanOps order.
// The default retains the established text-kernel numerical contract.
void rmsnorm_bf16(const gemma4_bf16 *x, const gemma4_bf16 *weight,
                  gemma4_bf16 *y, int num_rows, int hidden_dim, float eps,
                  gemma4Stream_t stream, bool vision_reduction_order = false);
// IDs must be in [0, vocab_size). Output must not alias the embedding table.
// sqrt(hidden_dim) is rounded to BF16 BEFORE the BF16 output multiplication.
void embedding_scaled_bf16(const gemma4_bf16 *table, const int32_t *ids,
                           gemma4_bf16 *y, std::size_t num_tokens,
                           int vocab_size, int hidden_dim, gemma4Stream_t stream);
void embedding_scaled_bf16(const gemma4_bf16 *table, const int64_t *ids,
                           gemma4_bf16 *y, std::size_t num_tokens,
                           int vocab_size, int hidden_dim, gemma4Stream_t stream);
} // namespace gemma4
