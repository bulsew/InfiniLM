#pragma once
#include "gemma4_common_kernels.h"
namespace gemma4 {
void audio_check_ids(const int64_t *, size_t, int64_t, int *, gemma4Stream_t);
void audio_transpose_rows(const gemma4_bf16 *, gemma4_bf16 *, int, int, gemma4Stream_t);
void audio_layout(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, bool, gemma4Stream_t);
void audio_pack_attention(const gemma4_bf16 *, const gemma4_bf16 *, const gemma4_bf16 *, const gemma4_bf16 *, const gemma4_bf16 *, float *, float *, float *, float *, int, int, int, int, int, float, float, gemma4Stream_t);
void audio_cap_scores(float *, const float *, int, int, int, int, int, int, float, float, gemma4Stream_t);
void audio_normalize(float *, int, int, gemma4Stream_t);
void audio_score_epilogue(float *, const float *, int, int, int, int, int, int, float, float, gemma4Stream_t);
void audio_unpack_attention(const float *, gemma4_bf16 *, int, int, int, int, int, gemma4Stream_t);
void audio_cast(const float *, const gemma4_bf16 *, gemma4_bf16 *, size_t, int, gemma4Stream_t);
void audio_layernorm_relu(gemma4_bf16 *, const gemma4_bf16 *, int, int, float, gemma4Stream_t);
void audio_pointwise(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, int, int, int, float, int, gemma4Stream_t);
void audio_conv_rmsnorm(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, int, int, float, gemma4Stream_t);
void audio_depthwise(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, gemma4Stream_t);
void audio_positions(gemma4_bf16 *, const float *, int, int, gemma4Stream_t);
} // namespace gemma4
