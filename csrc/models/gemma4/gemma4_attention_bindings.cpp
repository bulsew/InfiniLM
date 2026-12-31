#ifdef GEMMA4_WITH_METAX
#include "gemma4_eager_attention.hpp"
#include "kernels/gemma4_attention_kernels.h"
#include "kernels/gemma4_multimodal_kernels.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
void bind_gemma4_attention(py::module_ &m) {
    m.def("gemma4_multimodal_mask", [](uintptr_t out, int T, int S, int qs, int ks, int W, uintptr_t groups, uintptr_t positions) {
      if(!out||T<1||S<1||qs<0||ks<0||W<0){throw std::invalid_argument("invalid mask geometry");
}
      gemma4::attention_visibility(reinterpret_cast<uint8_t*>(out),T,S,qs,ks,W,reinterpret_cast<const int32_t*>(positions),reinterpret_cast<const int32_t*>(groups),nullptr);
      gemma4::runtime_check(gemma4StreamSynchronize(nullptr),"mask comparison"); }, py::arg("out"), py::arg("T"), py::arg("S"), py::arg("q_start"), py::arg("kv_start"), py::arg("window"), py::arg("groups") = 0, py::arg("slot_positions") = 0);
    m.def("gemma4_remap_ple_ids", [](uintptr_t ids, uintptr_t e, uintptr_t p, int T, int V, int64_t image, int64_t audio, int64_t video, int64_t pad) {gemma4::remap_ple_ids(reinterpret_cast<const int64_t*>(ids),reinterpret_cast<int64_t*>(e),reinterpret_cast<int64_t*>(p),T,V,image,audio,video,pad,nullptr);gemma4::runtime_check(gemma4StreamSynchronize(nullptr),"remap comparison"); });
    m.def("gemma4_scatter_rows", [](uintptr_t x, uintptr_t p, uintptr_t y, int N, int T, int H) {gemma4::scatter_rows_bf16(reinterpret_cast<const gemma4_bf16*>(x),reinterpret_cast<const int32_t*>(p),reinterpret_cast<gemma4_bf16*>(y),N,T,H,nullptr);gemma4::runtime_check(gemma4StreamSynchronize(nullptr),"scatter comparison"); });
    py::class_<gemma4::Gemma4EagerAttention>(m, "Gemma4EagerAttention")
        .def(py::init<>())
        .def("audit", [](gemma4::Gemma4EagerAttention &a) { return py::module_::import("json").attr("loads")(a.audit().dump()); })
        .def("run", [](gemma4::Gemma4EagerAttention &a, uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, int T, int S, int Q, int K, int D, int q_start, int kv_start, int W, float scale, uintptr_t stream, uintptr_t positions, uintptr_t groups, bool unchunked) {
            a.run(reinterpret_cast<const gemma4_bf16 *>(q), reinterpret_cast<const gemma4_bf16 *>(k),
                  reinterpret_cast<const gemma4_bf16 *>(v), reinterpret_cast<gemma4_bf16 *>(out),
                  T, S, Q, K, D, q_start, kv_start, W, scale, reinterpret_cast<gemma4Stream_t>(stream),
                  reinterpret_cast<const int32_t *>(positions), reinterpret_cast<const int32_t *>(groups), unchunked);
            gemma4::runtime_check(gemma4StreamSynchronize(reinterpret_cast<gemma4Stream_t>(stream)), "attention test complete"); }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"), py::arg("T"), py::arg("S"), py::arg("Q"), py::arg("K"), py::arg("D"), py::arg("q_start_pos") = 0, py::arg("kv_start_pos") = 0, py::arg("window") = 0, py::arg("scale") = 1.0f, py::arg("stream") = 0, py::arg("slot_positions") = 0, py::arg("d_img_group_ids") = 0, py::arg("unchunked") = false, py::call_guard<py::gil_scoped_release>());
}
#endif
