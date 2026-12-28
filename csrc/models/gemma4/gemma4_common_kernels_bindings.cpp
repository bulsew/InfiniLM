#ifdef GEMMA4_WITH_METAX
#include "models/gemma4/kernels/gemma4_common_kernels.h"
#include <pybind11/pybind11.h>
#include <cstdint>

namespace py = pybind11;
namespace {
template<class T> T *ptr(std::uintptr_t value) { return reinterpret_cast<T *>(value); }
gemma4Stream_t stream(std::uintptr_t value) { return reinterpret_cast<gemma4Stream_t>(value); }
}
void bind_gemma4_common_kernels(py::module_ &m) {
    m.def("gemma4_softcap_bf16", [](std::uintptr_t x, std::uintptr_t y, std::size_t n, float cap, std::uintptr_t s) {
        gemma4::softcap_bf16(ptr<const gemma4_bf16>(x), ptr<gemma4_bf16>(y), n, cap, stream(s));
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gemma4_softcap_f32", [](std::uintptr_t x, std::uintptr_t y, std::size_t n, float cap, std::uintptr_t s) {
        gemma4::softcap_f32(ptr<const float>(x), ptr<float>(y), n, cap, stream(s));
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gemma4_clamp_0d_bf16", [](std::uintptr_t x, std::uintptr_t lo, std::uintptr_t hi, std::uintptr_t y, std::size_t n, std::uintptr_t s) {
        gemma4::clamp_0d_bf16(ptr<const gemma4_bf16>(x), ptr<const gemma4_bf16>(lo), ptr<const gemma4_bf16>(hi), ptr<gemma4_bf16>(y), n, stream(s));
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gemma4_rmsnorm_bf16", [](std::uintptr_t x, std::uintptr_t w, std::uintptr_t y, int rows, int hidden, float eps, std::uintptr_t s) {
        gemma4::rmsnorm_bf16(ptr<const gemma4_bf16>(x), ptr<const gemma4_bf16>(w), ptr<gemma4_bf16>(y), rows, hidden, eps, stream(s));
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gemma4_embedding_scaled_bf16", [](std::uintptr_t w, std::uintptr_t ids, std::uintptr_t y, std::size_t tokens, int vocab, int hidden, bool int64_ids, std::uintptr_t s) {
        if (int64_ids) gemma4::embedding_scaled_bf16(ptr<const gemma4_bf16>(w), ptr<const int64_t>(ids), ptr<gemma4_bf16>(y), tokens, vocab, hidden, stream(s));
        else gemma4::embedding_scaled_bf16(ptr<const gemma4_bf16>(w), ptr<const int32_t>(ids), ptr<gemma4_bf16>(y), tokens, vocab, hidden, stream(s));
    }, py::call_guard<py::gil_scoped_release>());
}
#endif
