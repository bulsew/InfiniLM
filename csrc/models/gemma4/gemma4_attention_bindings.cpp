#ifdef GEMMA4_WITH_METAX
#include "gemma4_eager_attention.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
void bind_gemma4_attention(py::module_ &m) {
    py::class_<gemma4::Gemma4EagerAttention>(m, "Gemma4EagerAttention")
        .def(py::init<>())
        .def("audit", [](gemma4::Gemma4EagerAttention &a) { return py::module_::import("json").attr("loads")(a.audit().dump()); })
        .def("run", [](gemma4::Gemma4EagerAttention &a, uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out,
                       int T, int S, int Q, int K, int D, int q_start, int kv_start, int W, float scale,
                       uintptr_t stream, uintptr_t positions, uintptr_t groups, bool unchunked) {
            a.run(reinterpret_cast<const gemma4_bf16 *>(q), reinterpret_cast<const gemma4_bf16 *>(k),
                  reinterpret_cast<const gemma4_bf16 *>(v), reinterpret_cast<gemma4_bf16 *>(out),
                  T, S, Q, K, D, q_start, kv_start, W, scale, reinterpret_cast<gemma4Stream_t>(stream),
                  reinterpret_cast<const int32_t *>(positions), reinterpret_cast<const int32_t *>(groups), unchunked);
            gemma4::runtime_check(gemma4StreamSynchronize(reinterpret_cast<gemma4Stream_t>(stream)), "attention test complete");
        }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"), py::arg("T"), py::arg("S"),
           py::arg("Q"), py::arg("K"), py::arg("D"), py::arg("q_start_pos") = 0, py::arg("kv_start_pos") = 0,
           py::arg("window") = 0, py::arg("scale") = 1.0f, py::arg("stream") = 0,
           py::arg("slot_positions") = 0, py::arg("d_img_group_ids") = 0, py::arg("unchunked") = false,
           py::call_guard<py::gil_scoped_release>());
}
#endif
