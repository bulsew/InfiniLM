#include <mcr/mc_runtime_api.h>
#include <dlfcn.h>
#include <cstdint>
namespace {
thread_local bool active=false;
thread_local uint64_t d2h=0,d2h_bytes=0,max_d2h=0,h2d=0,allocs=0,frees=0;
void observe(size_t n,mcMemcpyKind k){if(!active)return;if(k==mcMemcpyDeviceToHost){++d2h;d2h_bytes+=n;if(n>max_d2h)max_d2h=n;}if(k==mcMemcpyHostToDevice)h2d+=n;}
}
extern "C" {
void cache_guard_begin(){active=true;d2h=d2h_bytes=max_d2h=h2d=allocs=frees=0;}
void cache_guard_end(){active=false;}
uint64_t cache_guard_d2h(){return d2h;}
uint64_t cache_guard_d2h_bytes(){return d2h_bytes;}
uint64_t cache_guard_max_d2h(){return max_d2h;}
uint64_t cache_guard_h2d_bytes(){return h2d;}
uint64_t cache_guard_allocs(){return allocs;}
uint64_t cache_guard_frees(){return frees;}
mcError_t mcMemcpy(void*d,const void*s,size_t n,mcMemcpyKind k){using F=mcError_t(*)(void*,const void*,size_t,mcMemcpyKind);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"mcMemcpy"));observe(n,k);return f?f(d,s,n,k):mcErrorInvalidValue;}
mcError_t mcMemcpyAsync(void*d,const void*s,size_t n,mcMemcpyKind k,mcStream_t st){using F=mcError_t(*)(void*,const void*,size_t,mcMemcpyKind,mcStream_t);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"mcMemcpyAsync"));observe(n,k);return f?f(d,s,n,k,st):mcErrorInvalidValue;}
mcError_t mcMalloc(void**p,size_t n){using F=mcError_t(*)(void**,size_t);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"mcMalloc"));if(active)++allocs;return f?f(p,n):mcErrorInvalidValue;}
mcError_t mcFree(void*p){using F=mcError_t(*)(void*);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"mcFree"));if(active)++frees;return f?f(p):mcErrorInvalidValue;}
}
