#pragma once
#include "gemma4_maca_compat.h"
#include <cstdint>
namespace gemma4 {
void attention_mask_softmax(float *, int, int, int, int, int, int,
                            const int32_t *, gemma4Stream_t);
}
