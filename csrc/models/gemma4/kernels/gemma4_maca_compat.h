#pragma once

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(USE_HPCC_MARS) || defined(__HPCC__)
#  if __has_include(<hcr/hc_runtime.h>)
#    include <hcr/hc_runtime.h>
#  elif __has_include(<hc_runtime.h>)
#    include <hc_runtime.h>
#  else
#    error "Gemma4 requires HPCC hc_runtime.h"
#  endif
#  if __has_include(<hcr/hc_bf16.h>)
#    include <hcr/hc_bf16.h>
#  elif __has_include(<hc_bf16.h>)
#    include <hc_bf16.h>
#  else
#    error "Gemma4 requires HPCC hc_bf16.h"
#  endif
using gemma4_bf16 = __hpcc_bfloat16;
using gemma4Stream_t = hcStream_t;
using gemma4Error_t = hcError_t;
using gemma4DeviceProp_t = hcDeviceProp_t;
#  define gemma4GetLastError hcGetLastError
#  define gemma4GetErrorString hcGetErrorString
#  define gemma4StreamSynchronize hcStreamSynchronize
#  define gemma4MemcpyAsync hcMemcpyAsync
#  define gemma4MemcpyDeviceToHost hcMemcpyDeviceToHost
#  define gemma4MemcpyDeviceToDevice hcMemcpyDeviceToDevice
#  define gemma4MemcpyHostToDevice hcMemcpyHostToDevice
#  define gemma4MemsetAsync hcMemsetAsync
#  define gemma4GetDevice hcGetDevice
#  define gemma4GetDeviceProperties hcGetDeviceProperties
#  define gemma4StreamCreate hcStreamCreate
#  define gemma4StreamDestroy hcStreamDestroy
#  define gemma4MemGetInfo hcMemGetInfo
#  define gemma4Malloc hcMalloc
#  define gemma4Free hcFree
#else
#  if __has_include(<mcr/mc_runtime.h>)
#    include <mcr/mc_runtime.h>
#  elif __has_include(<mc_runtime.h>)
#    include <mc_runtime.h>
#  else
#    error "Gemma4 requires MACA mc_runtime.h"
#  endif
#  if __has_include(<maca_bfloat16.h>)
#    include <maca_bfloat16.h>
#  elif __has_include(<common/maca_bfloat16.h>)
#    include <common/maca_bfloat16.h>
#  else
#    error "Gemma4 requires MACA maca_bfloat16.h"
#  endif
using gemma4_bf16 = __maca_bfloat16;
using gemma4Stream_t = mcStream_t;
using gemma4Error_t = mcError_t;
using gemma4DeviceProp_t = mcDeviceProp_t;
#  define gemma4GetLastError mcGetLastError
#  define gemma4GetErrorString mcGetErrorString
#  define gemma4StreamSynchronize mcStreamSynchronize
#  define gemma4MemcpyAsync mcMemcpyAsync
#  define gemma4MemcpyDeviceToHost mcMemcpyDeviceToHost
#  define gemma4MemcpyDeviceToDevice mcMemcpyDeviceToDevice
#  define gemma4MemcpyHostToDevice mcMemcpyHostToDevice
#  define gemma4MemsetAsync mcMemsetAsync
#  define gemma4GetDevice mcGetDevice
#  define gemma4GetDeviceProperties mcGetDeviceProperties
#  define gemma4StreamCreate mcStreamCreate
#  define gemma4StreamDestroy mcStreamDestroy
#  define gemma4MemGetInfo mcMemGetInfo
#  define gemma4Malloc mcMalloc
#  define gemma4Free mcFree
#endif

constexpr int kMetaXWavefrontSize = 64;

namespace gemma4 {

__host__ __device__ inline float bf16_to_f32(gemma4_bf16 value) {
    return __bfloat162float(value);
}

__host__ __device__ inline gemma4_bf16 f32_to_bf16(float value) {
    return __float2bfloat16_rn(value);
}

inline bool is_sync_debug_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("GEMMA4_SYNC_DEBUG");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

inline void check_kernel_launch(gemma4Stream_t stream, const char *context) {
    const auto launch_error = gemma4GetLastError();
    if (launch_error != 0) {
        throw std::runtime_error(std::string("[Gemma4 Kernel Launch Error] ")
                                 + context + ": " + gemma4GetErrorString(launch_error));
    }
    if (is_sync_debug_enabled()) {
        const auto execution_error = gemma4StreamSynchronize(stream);
        if (execution_error != 0) {
            throw std::runtime_error(std::string("[Gemma4 Kernel Exec Error] ")
                                     + context + ": " + gemma4GetErrorString(execution_error));
        }
    }
}
} // namespace gemma4

#define GEMMA4_CHECK_KERNEL_LAUNCH(stream, ctx_msg) \
    do { ::gemma4::check_kernel_launch((stream), (ctx_msg)); } while (false)
