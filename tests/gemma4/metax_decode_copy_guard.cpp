#include <mcr/mc_runtime_api.h>
#include <dlfcn.h>
#include <cstdint>
namespace {thread_local bool active=false;thread_local uint64_t count=0,bytes=0,largest=0;
void observe(size_t n,mcMemcpyKind k){if(active&&k==mcMemcpyDeviceToHost){++count;bytes+=n;if(n>largest)largest=n;}}}
extern "C" {
void gemma4_decode_guard_begin(){active=true;count=bytes=largest=0;}
void gemma4_decode_guard_end(){active=false;}
uint64_t gemma4_decode_guard_count(){return count;}
uint64_t gemma4_decode_guard_bytes(){return bytes;}
uint64_t gemma4_decode_guard_max(){return largest;}
mcError_t mcMemcpy(void*d,const void*s,size_t n,mcMemcpyKind k){using F=mcError_t(*)(void*,const void*,size_t,mcMemcpyKind);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"mcMemcpy"));observe(n,k);return f?f(d,s,n,k):mcErrorInvalidValue;}
mcError_t mcMemcpyAsync(void*d,const void*s,size_t n,mcMemcpyKind k,mcStream_t st){using F=mcError_t(*)(void*,const void*,size_t,mcMemcpyKind,mcStream_t);static auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,"mcMemcpyAsync"));observe(n,k);return f?f(d,s,n,k,st):mcErrorInvalidValue;}
}
