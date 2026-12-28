// Test-only runtime interposition. Observe copies only inside an Ops Cast call.
#include <mcr/mc_runtime_api.h>
#include <dlfcn.h>
#include <cstdint>

namespace {
thread_local bool active = false;
thread_local uint64_t d2h = 0;
thread_local uint64_t h2d = 0;
void observe(mcMemcpyKind kind) {
    if (!active) return;
    if (kind == mcMemcpyDeviceToHost) ++d2h;
    if (kind == mcMemcpyHostToDevice) ++h2d;
}
}
extern "C" {
void step21_guard_begin() { active=true; }
void step21_guard_end() { active=false; }
uint64_t step21_guard_d2h_count() { return d2h; }
uint64_t step21_guard_h2d_count() { return h2d; }
mcError_t mcMemcpy(void *dst, const void *src, size_t bytes, mcMemcpyKind kind) {
    using Fn=mcError_t(*)(void*,const void*,size_t,mcMemcpyKind);
    static auto real=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"mcMemcpy"));
    observe(kind);
    return real ? real(dst,src,bytes,kind) : mcErrorInvalidValue;
}
mcError_t mcMemcpyAsync(void *dst,const void *src,size_t bytes,mcMemcpyKind kind,mcStream_t stream) {
    using Fn=mcError_t(*)(void*,const void*,size_t,mcMemcpyKind,mcStream_t);
    static auto real=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"mcMemcpyAsync"));
    observe(kind);
    return real ? real(dst,src,bytes,kind,stream) : mcErrorInvalidValue;
}
}
