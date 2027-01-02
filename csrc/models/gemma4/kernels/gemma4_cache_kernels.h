#pragma once
#include "gemma4_maca_compat.h"
namespace gemma4 {
void cache_write(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, int, bool, gemma4Stream_t);
void cache_positions(int32_t *, int, int, int, gemma4Stream_t);
void cache_gather(const gemma4_bf16 *, gemma4_bf16 *, int, int, int, int, int, int, bool, gemma4Stream_t);
void cache_ring_mask(gemma4_bf16 *, const int32_t *, int, int, int, int, int, int, gemma4Stream_t);
void cache_compare(const gemma4_bf16 *, const gemma4_bf16 *, int64_t *, size_t, gemma4Stream_t);
void cache_read_chronological(const gemma4_bf16 *, const gemma4_bf16 *, const int32_t *,
                              gemma4_bf16 *, gemma4_bf16 *, int32_t *, int, int, int, int, int, gemma4Stream_t);
} // namespace gemma4
