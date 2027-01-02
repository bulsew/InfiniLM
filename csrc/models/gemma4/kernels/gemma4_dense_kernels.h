#pragma once
#include "gemma4_common_kernels.h"
namespace gemma4 {
void dense_prepare_rope(const float *, gemma4_bf16 *, gemma4_bf16 *, int, int, gemma4Stream_t);
void dense_rope(const gemma4_bf16 *, gemma4_bf16 *, const gemma4_bf16 *, const gemma4_bf16 *, int, int, int, int, gemma4Stream_t);
void dense_geglu(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, size_t, gemma4Stream_t);
void dense_binary(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, size_t, int, float, gemma4Stream_t);
void dense_scalar(const gemma4_bf16 *, const gemma4_bf16 *, gemma4_bf16 *, size_t, gemma4Stream_t);
void dense_ple_slice(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, gemma4Stream_t);
void dense_embedding(const gemma4_bf16 *, const int64_t *, gemma4_bf16 *, int, int, int, float, gemma4Stream_t);
void dense_pack_q(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, gemma4Stream_t);
void dense_cache(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, int, gemma4Stream_t);
void dense_repeat(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, int, gemma4Stream_t);
void dense_unpack(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, gemma4Stream_t);
void dense_mask(gemma4_bf16 *, int, int, int, int, int, gemma4Stream_t);
void dense_argmax(const gemma4_bf16 *, int64_t *, int, gemma4Stream_t);
} // namespace gemma4
