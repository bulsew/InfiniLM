#pragma once
#include "gemma4_common_kernels.h"
namespace gemma4 {
void vision_pack_reference_key(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, gemma4Stream_t);
void vision_cast_rows(const float *, gemma4_bf16 *, int, int, int, int, gemma4Stream_t);
void vision_pixels(const float *, gemma4_bf16 *, size_t, gemma4Stream_t);
void vision_position(gemma4_bf16 *, const gemma4_bf16 *, const int32_t *, int, int, int, gemma4Stream_t);
void vision_rope(const gemma4_bf16 *, gemma4_bf16 *, const int32_t *, int, int, int, const float *, gemma4Stream_t);
void vision_pack_probs(gemma4_bf16 *, int, int, gemma4Stream_t);
void vision_expand_scores(float *, int, int, gemma4Stream_t);
void vision_mask_softmax(float *, int, int, int, const int32_t *, gemma4Stream_t);
void vision_pool_map(const int32_t *, int32_t *, int, int, int, int, gemma4Stream_t);
void vision_pool(const gemma4_bf16 *, const int32_t *, float *, int, int, int, gemma4Stream_t);
void vision_standardize(const float *, const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, size_t, int, gemma4Stream_t);
} // namespace gemma4
