#pragma once
#include "gemma4_maca_compat.h"
#include <cstdint>
namespace gemma4 {
void attention_expand_packed_scores(float *, int, int, gemma4Stream_t);
void attention_mask_softmax(float *, int, int, int, int, int, int,
                            const int32_t *, gemma4Stream_t, const int32_t * = nullptr);
void attention_visibility(uint8_t *, int, int, int, int, int, const int32_t *, const int32_t *, gemma4Stream_t);
} // namespace gemma4
