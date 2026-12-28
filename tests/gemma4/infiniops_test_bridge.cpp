// Test-only C transport over the installed InfiniOps public C++ ABI.
// No provider implementation is compiled into this bridge.
#include <infini/ops.h>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <dlfcn.h>

namespace {
using namespace infini::ops;
thread_local std::string error;
thread_local uint64_t calls = 0;
struct View {
    void *data;
    int dtype;
    int ndim;
    const int64_t *shape;
    const int64_t *strides;
    int device;
};
DataType dtype(int value) {
    switch (value) {
        case 0: return DataType::kFloat32;
        case 1: return DataType::kBFloat16;
        case 2: return DataType::kFloat16;
        case 3: return DataType::kInt32;
        case 4: return DataType::kInt64;
        default: throw std::invalid_argument("unknown test dtype");
    }
}
Tensor tensor(const View &v) {
    Tensor::Shape shape;
    Tensor::Strides strides;
    for (int i = 0; i < v.ndim; ++i) {
        if (v.shape[i] < 0 || v.strides[i] < 0) throw std::invalid_argument("negative shape/stride");
        shape.push_back(v.shape[i]); strides.push_back(v.strides[i]);
    }
    return Tensor{v.data, shape, dtype(v.dtype), Device{Device::Type::kMetax, v.device}, strides};
}
Handle handle(void *stream) { Handle h; h.set_stream(stream); return h; }
Config native_config() { Config c; c.set_implementation_index(0); return c; }
template<class F> int checked(F function) {
    try { error.clear(); function(); ++calls; return 0; }
    catch (const std::exception &e) { error=e.what(); return 1; }
}
}

extern "C" {
const char *step21_error() { return error.c_str(); }
uint64_t step21_metax_calls() { return calls; }
int step21_cast_slots() { return Cast::active_implementation_indices(Device::Type::kMetax).size(); }
int step21_softmax(const View *x, const View *out, int64_t dim, void *stream) {
    return checked([&] { Softmax::Call(handle(stream), native_config(), tensor(*x), dim,
                                     std::optional<DataType>{}, tensor(*out)); });
}
int step21_gemm(const View *a, const View *b, const View *c, const View *out,
                float alpha, float beta, void *stream) {
    return checked([&] {
        const std::optional<Tensor> cv = c ? std::optional<Tensor>{tensor(*c)} : std::nullopt;
        Gemm::Call(handle(stream), native_config(), tensor(*a), tensor(*b), cv,
                   std::optional<float>{alpha}, std::optional<float>{beta},
                   std::optional<int>{0}, std::optional<int>{0}, tensor(*out));
    });
}
int step21_cast(const View *x, const View *out, void *stream) {
    using Guard=void(*)();
    auto begin=reinterpret_cast<Guard>(dlsym(RTLD_DEFAULT,"step21_guard_begin"));
    auto end=reinterpret_cast<Guard>(dlsym(RTLD_DEFAULT,"step21_guard_end"));
    if (begin) begin();
    const int result=checked([&] { Cast::Call(handle(stream), native_config(), tensor(*x), tensor(*out)); });
    if (end) end();
    return result;
}
}
