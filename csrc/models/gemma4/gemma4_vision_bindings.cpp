#ifdef GEMMA4_WITH_METAX
#include "gemma4_vision_encoder.hpp"
#include "kernels/gemma4_vision_kernels.h"
#include <cmath>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
void bind_gemma4_vision(py::module_ &m) {
    using gemma4::Gemma4VisionEncoder;
    py::class_<Gemma4VisionEncoder>(m, "Gemma4VisionEncoder")
        .def(py::init<const std::string &>())
        .def("enable_probes", &Gemma4VisionEncoder::enable_probes)
        .def("probe_views", [](Gemma4VisionEncoder &v) {py::dict d;for(auto &[n,b]:v.probe_buffers){d[py::str(n)]=py::make_tuple(reinterpret_cast<uintptr_t>(b->data),v.probe_shapes.at(n));
}return d; })
        .def("expected_weights", [](Gemma4VisionEncoder &v) { return v.weights.expected; })
        .def("allocate_weight_on_device", [](Gemma4VisionEncoder &v, const std::string &n, const std::vector<int64_t> &s) { v.weights.allocate_weight_on_device(n, s); })
        .def("copy_weight_slice_h2d", [](Gemma4VisionEncoder &v, const std::string &n, uintptr_t p, size_t o, size_t b) { v.weights.copy_weight_slice_h2d(n, p, o, b); })
        .def("audit", [](Gemma4VisionEncoder &v) { return py::module_::import("json").attr("loads")(v.audit().dump()); })
        .def("trim_memory", [](Gemma4VisionEncoder &v) { return py::module_::import("json").attr("loads")(v.trim_memory().dump()); })
        .def("encode", [](Gemma4VisionEncoder &v, uintptr_t pixels, uintptr_t positions, uintptr_t out, int N, int width, int height, uintptr_t stream, uintptr_t tower, int reference_batch) { v.encode(reinterpret_cast<const float *>(pixels), reinterpret_cast<const int32_t *>(positions), reinterpret_cast<gemma4_bf16 *>(out), N, width, height, reinterpret_cast<gemma4Stream_t>(stream), reinterpret_cast<gemma4_bf16 *>(tower), reference_batch); }, py::arg("pixels"), py::arg("positions"), py::arg("out"), py::arg("patch_count"), py::arg("patch_width"), py::arg("patch_height"), py::arg("stream") = 0, py::arg("tower_out") = 0, py::arg("reference_batch") = 1, py::call_guard<py::gil_scoped_release>())
        .def("attention_probe", [](Gemma4VisionEncoder &v, uintptr_t q, uintptr_t k, uintptr_t val, uintptr_t out, uintptr_t p, int N, uintptr_t s) { v.attention_probe(reinterpret_cast<const gemma4_bf16 *>(q), reinterpret_cast<const gemma4_bf16 *>(k), reinterpret_cast<const gemma4_bf16 *>(val), reinterpret_cast<gemma4_bf16 *>(out), reinterpret_cast<const int32_t *>(p), N, reinterpret_cast<gemma4Stream_t>(s)); }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"), py::arg("positions"), py::arg("N"), py::arg("stream") = 0, py::call_guard<py::gil_scoped_release>());
    m.def("gemma4_vision_norm", [](uintptr_t x, uintptr_t w, uintptr_t y, int N, int D, float eps) {
        gemma4::rmsnorm_bf16(reinterpret_cast<const gemma4_bf16 *>(x), reinterpret_cast<const gemma4_bf16 *>(w), reinterpret_cast<gemma4_bf16 *>(y), N, D, eps, nullptr, true);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "vision norm formula");
    });
    m.def("gemma4_vision_position", [](uintptr_t x, uintptr_t w, uintptr_t p, int N, int H, int P) {
        gemma4::vision_position(reinterpret_cast<gemma4_bf16 *>(x), reinterpret_cast<const gemma4_bf16 *>(w), reinterpret_cast<const int32_t *>(p), N, H, P, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "position formula");
    });
    m.def("gemma4_vision_softmax", [](uintptr_t x, uintptr_t p, int Q, int N) {
        gemma4::vision_mask_softmax(reinterpret_cast<float *>(x), Q, N, N, reinterpret_cast<const int32_t *>(p), nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "softmax formula");
    });
    m.def("gemma4_vision_pool", [](uintptr_t x, uintptr_t p, uintptr_t map, uintptr_t y, int N, int width, int L, int H, int k) {
        gemma4::runtime_check(gemma4MemsetAsync(reinterpret_cast<void *>(map), 255, size_t(L) * k * k * 4, nullptr), "formula map init");
        gemma4::vision_pool_map(reinterpret_cast<const int32_t *>(p), reinterpret_cast<int32_t *>(map), N, width, L, k, nullptr);
        gemma4::vision_pool(reinterpret_cast<const gemma4_bf16 *>(x), reinterpret_cast<const int32_t *>(map), reinterpret_cast<float *>(y), L, H, k, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "pool formula");
    });
    m.def("gemma4_vision_standardize", [](uintptr_t x, uintptr_t b, uintptr_t a, uintptr_t y, int N, int H) {
        gemma4::vision_standardize(reinterpret_cast<const float *>(x), reinterpret_cast<const gemma4_bf16 *>(b), reinterpret_cast<const gemma4_bf16 *>(a), reinterpret_cast<gemma4_bf16 *>(y), size_t(N) * H, H, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "standardize formula");
    });
    m.def("gemma4_vision_rope", [](uintptr_t x, uintptr_t y, uintptr_t p, int N, int H, int D, float theta) {
        std::vector<float> inverse(D / 4);
        for (int j = 0; j < D / 4; ++j) {
            inverse[j] = 1.f / std::pow(theta, float(2 * j) / float(D / 2));
        }
        gemma4::DeviceBuffer freq(inverse.size() * 4, gemma4::make_memory_pool());
        gemma4::runtime_check(gemma4MemcpyAsync(freq.data, inverse.data(), freq.bytes, gemma4MemcpyHostToDevice, nullptr), "formula frequency upload");
        gemma4::vision_rope(reinterpret_cast<const gemma4_bf16 *>(x), reinterpret_cast<gemma4_bf16 *>(y), reinterpret_cast<const int32_t *>(p), N, H, D, static_cast<const float *>(freq.data), nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "rotary formula");
    });
}
#endif
