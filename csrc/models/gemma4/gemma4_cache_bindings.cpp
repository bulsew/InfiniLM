#ifdef GEMMA4_WITH_METAX
#include "gemma4_for_causal_lm.hpp"
#include "kernels/gemma4_cache_kernels.h"
#include "kernels/gemma4_dense_kernels.h"
#include <algorithm>
#include <chrono>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
namespace {
py::object json(const nlohmann::json &j) { return py::module_::import("json").attr("loads")(j.dump()); }
nlohmann::json compare(gemma4::Gemma4ForCausalLM &model, const std::vector<int64_t> &ids, int steps) {
    using namespace gemma4;
    auto &ring = *model.require_decoder();
    if (ring.linear_reference || steps < 1 || ids.size() + steps > size_t(ring.capacity)) {
        throw std::runtime_error("invalid ring/linear comparison request");
    }
    ring.reset_cursor_only();
    ring.probes_enabled = false;
    StrictDecoder reference(ring.config, ring.capacity, ring.stream);
    reference.set_linear_reference(true);
    reference.weights.entries = ring.weights.entries;
    auto a = reinterpret_cast<gemma4_bf16 *>(model.forward_logits_at_last_token(ids));
    auto input = reference.buffer("test_input", ids.size() * 4);
    runtime_check(gemma4MemcpyAsync(input, ids.data(), ids.size() * 8, gemma4MemcpyHostToDevice, reference.stream), "reference prompt");
    auto b = reference.forward(reinterpret_cast<int64_t *>(input), ids.size(), 0);
    runtime_check(gemma4StreamSynchronize(reference.stream), "reference prefill");
    auto prefill = ring.kv_cache->audit();
    auto flag = ring.buffer("comparison_flag", 4), token = ring.buffer("comparison_token", 4);
    std::vector<int64_t> tokens;
    for (int step = 0; step <= steps; ++step) {
        runtime_check(gemma4StreamSynchronize(ring.stream), "ring row ready");
        runtime_check(gemma4StreamSynchronize(reference.stream), "linear row ready");
        runtime_check(gemma4MemsetAsync(flag, 0, 8, ring.stream), "clear comparison flag");
        cache_compare(a, b, reinterpret_cast<int64_t *>(flag), ring.config.vocab_size, ring.stream);
        int64_t different = 0;
        runtime_check(gemma4MemcpyAsync(&different, flag, 8, gemma4MemcpyDeviceToHost, ring.stream), "compare control flag");
        runtime_check(gemma4StreamSynchronize(ring.stream), "comparison complete");
        if (different) {
            throw std::runtime_error("ring/linear logits differ bitwise at decode step " + std::to_string(step));
        }
        if (step == steps) {
            break;
        }
        dense_argmax(a, reinterpret_cast<int64_t *>(token), ring.config.vocab_size, ring.stream);
        int64_t next;
        runtime_check(gemma4MemcpyAsync(&next, token, 8, gemma4MemcpyDeviceToHost, ring.stream), "compare next token");
        runtime_check(gemma4StreamSynchronize(ring.stream), "token ready");
        tokens.push_back(next);
        a = ring.forward(reinterpret_cast<int64_t *>(token), 1, ring.position);
        b = reference.forward(reinterpret_cast<int64_t *>(token), 1, reference.position);
    }
    runtime_check(gemma4StreamSynchronize(ring.stream), "ring final");
    runtime_check(gemma4StreamSynchronize(reference.stream), "reference final");
    return {{"prefill_tokens", ids.size()}, {"decode_steps", steps}, {"compared_logit_rows", steps + 1}, {"bitwise_equal", true}, {"max_abs", 0.0}, {"token_ids", tokens}, {"prefill_transient_bytes_after_prefill", prefill["prefill_transient_bytes"]}, {"peak_transient_bytes", prefill["peak_transient_bytes"]}, {"final_cache_audit", ring.kv_cache->audit()}};
}
} // namespace
void bind_gemma4_cache(py::module_ &m) {
    py::class_<gemma4::Gemma4KVCache, std::shared_ptr<gemma4::Gemma4KVCache>>(m, "Gemma4KVCache")
        .def(py::init([](const std::string &path, int cap, bool linear) { return std::make_shared<gemma4::Gemma4KVCache>(gemma4::Gemma4Config::from_json(path), cap, nullptr, linear); }), py::arg("config_path"), py::arg("max_cache_len"), py::arg("linear_reference") = false)
        .def("audit", [](gemma4::Gemma4KVCache &c) { return json(c.audit()); })
        .def("get_layer_kv", [](gemma4::Gemma4KVCache &c, int layer) {auto view=c.get_layer_kv(layer,0,c.current_seq_len_);return py::make_tuple(reinterpret_cast<uintptr_t>(view.k),reinterpret_cast<uintptr_t>(view.v)); })
        .def("reset_cursor_only", &gemma4::Gemma4KVCache::reset_cursor_only)
        .def("benchmark_resets", [](gemma4::Gemma4KVCache &c, int count) {
            if (count < 1 || count > 10000) {
                throw std::runtime_error("invalid reset benchmark count");
            }
            std::vector<double> ms;
            {
                py::gil_scoped_release release;
                for (int i = -10; i < count; ++i) {
                    auto start = std::chrono::steady_clock::now();
                    c.reset_cursor_only();
                    gemma4::runtime_check(gemma4StreamSynchronize(c.stream), "reset benchmark sync");
                    auto end = std::chrono::steady_clock::now();
                    if (i >= 0) {
                        ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());
                    }
                }
            }
            std::sort(ms.begin(), ms.end());
            return json({{"count", count}, {"min_ms", ms.front()}, {"median_ms", ms[ms.size() / 2]}, {"p95_ms", ms[ms.size() * 95 / 100]}, {"max_ms", ms.back()}});
        })
        .def("append_test", [](gemma4::Gemma4KVCache &c, uintptr_t k, uintptr_t v, int T) {
            int pos = c.current_seq_len_;
            c.begin_step(T, pos);
            for (auto &s : c.config.layer_specs) {
                if (s.owns_kv) {
                    c.write(s.layer_idx, reinterpret_cast<gemma4_bf16 *>(k), reinterpret_cast<gemma4_bf16 *>(v), T, pos);
                }
            }
            c.finish_step(pos + T);
            gemma4::runtime_check(gemma4StreamSynchronize(c.stream), "test append");
        })
        .def("gather_test", [](gemma4::Gemma4KVCache &c, int layer, uintptr_t k, uintptr_t v, uintptr_t scores) {
            auto &s = c.config.layer_specs.at(layer);
            auto view = c.get_layer_kv(layer, 1, c.current_seq_len_ - 1);
            gemma4::cache_gather(view.k, reinterpret_cast<gemma4_bf16 *>(k), view.count, s.num_q_heads, s.num_kv_heads, s.head_dim, view.first, view.slots, view.ring, c.stream);
            gemma4::cache_gather(view.v, reinterpret_cast<gemma4_bf16 *>(v), view.count, s.num_q_heads, s.num_kv_heads, s.head_dim, view.first, view.slots, view.ring, c.stream);
            if (view.ring) {
                gemma4::cache_ring_mask(reinterpret_cast<gemma4_bf16 *>(scores), view.positions, s.num_q_heads, 1, view.count, c.current_seq_len_ - 1, view.first, *s.sliding_window, c.stream);
            }
            gemma4::runtime_check(gemma4StreamSynchronize(c.stream), "test gather");
            return view.count;
        });
    m.def("gemma4_compare_linear", [](gemma4::Gemma4ForCausalLM &model, const std::vector<int64_t> &ids, int steps) {nlohmann::json result;{py::gil_scoped_release release;result=compare(model,ids,steps);}return json(result); });
}
#endif
