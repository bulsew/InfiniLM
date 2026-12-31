#pragma once
#include "gemma4_maca_compat.h"
#include <cstdint>
namespace gemma4 {
struct ScatterRows {
    const gemma4_bf16 *src;
    const int32_t *positions;
    int rows;
};
void scatter_rows_bf16(const gemma4_bf16 *, const int32_t *, gemma4_bf16 *, int, int, int, gemma4Stream_t);
void remap_ple_ids(const int64_t *, int64_t *, int64_t *, int, int, int64_t, int64_t, int64_t, int64_t, gemma4Stream_t);
} // namespace gemma4
