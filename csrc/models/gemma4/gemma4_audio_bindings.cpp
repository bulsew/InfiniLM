#ifdef GEMMA4_WITH_METAX
#include "gemma4_audio_encoder.hpp"
#include "kernels/gemma4_audio_kernels.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
void bind_gemma4_audio(py::module_ &m) {
    using gemma4::Gemma4AudioEncoder;
    py::class_<Gemma4AudioEncoder>(m, "Gemma4AudioEncoder")
        .def(py::init<const std::string &>())
        .def("expected_weights", [](Gemma4AudioEncoder &a) { return a.weights.expected; })
        .def("allocate_weight_on_device", [](Gemma4AudioEncoder &a, const std::string &n, const std::vector<int64_t> &s) { a.weights.allocate_weight_on_device(n, s); })
        .def("copy_weight_slice_h2d", [](Gemma4AudioEncoder &a, const std::string &n, uintptr_t p, size_t o, size_t b) { a.weights.copy_weight_slice_h2d(n, p, o, b); })
        .def("encode", [](Gemma4AudioEncoder &a, uintptr_t p, uintptr_t out, int T, int valid, uintptr_t s, uintptr_t tower) { a.encode(reinterpret_cast<const float *>(p), reinterpret_cast<gemma4_bf16 *>(out), T, valid, reinterpret_cast<gemma4Stream_t>(s), reinterpret_cast<gemma4_bf16 *>(tower)); }, py::arg("features"), py::arg("out"), py::arg("frames"), py::arg("valid_frames"), py::arg("stream") = 0, py::arg("tower_out") = 0, py::call_guard<py::gil_scoped_release>())
        .def("encode_call_count", &Gemma4AudioEncoder::encode_call_count, py::arg("reset") = false)
        .def("audit", [](Gemma4AudioEncoder &a) { return py::module_::import("json").attr("loads")(a.audit().dump()); })
        .def("trim_memory", [](Gemma4AudioEncoder &a) { return py::module_::import("json").attr("loads")(a.trim_memory().dump()); });

    m.def("gemma4_audio_layernorm_relu", [](uintptr_t x, uintptr_t w, int rows, int C, float eps) {
        if (rows < 1 || (C != 32 && C != 128) || eps <= 0) {
            throw std::invalid_argument("[Gemma4Audio] invalid subsample norm shape");
        }
        gemma4::audio_layernorm_relu(reinterpret_cast<gemma4_bf16 *>(x), reinterpret_cast<const gemma4_bf16 *>(w), rows, C, eps, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "audio LayerNorm formula");
    });
    m.def("gemma4_audio_conv_rmsnorm", [](uintptr_t x, uintptr_t w, uintptr_t y, int T, int H, float eps) {
        if (!x || !w || !y || T < 1 || H < 1 || !(eps > 0)) {
            throw std::invalid_argument("[Gemma4Audio] invalid convolution RMS shape");
        }
        gemma4::audio_conv_rmsnorm(reinterpret_cast<const gemma4_bf16 *>(x), reinterpret_cast<const gemma4_bf16 *>(w), reinterpret_cast<gemma4_bf16 *>(y), T, H, eps, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "audio convolution RMS formula");
    });
    m.def("gemma4_audio_pointwise", [](uintptr_t x, uintptr_t b, uintptr_t y, int T, int H, int op, float scale, int valid) {
        if (T < 1 || H < 1 || op < 0 || op > 3 || valid < 0 || valid > T) {
            throw std::invalid_argument("[Gemma4Audio] invalid pointwise probe");
        }
        gemma4::audio_pointwise(reinterpret_cast<const gemma4_bf16 *>(x), reinterpret_cast<const gemma4_bf16 *>(b), reinterpret_cast<gemma4_bf16 *>(y), T, H, op, scale, valid, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "audio pointwise formula");
    });
    m.def("gemma4_audio_depthwise", [](uintptr_t x, uintptr_t w, uintptr_t y, int T, int H, int K, int valid) {
        if (T < 1 || H < 1 || K < 1 || valid < 0 || valid > T) {
            throw std::invalid_argument("[Gemma4Audio] invalid depthwise probe");
        }
        gemma4::audio_depthwise(reinterpret_cast<const gemma4_bf16 *>(x), reinterpret_cast<const gemma4_bf16 *>(w), reinterpret_cast<gemma4_bf16 *>(y), T, H, K, valid, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "audio causal convolution formula");
    });
    m.def("gemma4_audio_scores", [](uintptr_t ac, uintptr_t bd, int T, int heads, int chunk, int left, int valid) {
        if (T < 1 || heads < 1 || chunk < 1 || left < 2 || chunk + left - 1 > 256 || valid < 0 || valid > T) {
            throw std::invalid_argument("[Gemma4Audio] invalid scores probe");
        }
        gemma4::audio_score_epilogue(reinterpret_cast<float *>(ac), reinterpret_cast<const float *>(bd), T, heads, chunk, left, valid, heads * ((T + chunk - 1) / chunk) * chunk, 50.f, -1e9f, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "audio score formula");
    });
}
#endif
