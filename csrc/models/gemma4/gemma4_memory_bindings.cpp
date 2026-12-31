#ifdef GEMMA4_WITH_METAX
#include "gemma4_for_causal_lm.hpp"
#include "gemma4_memory_plan.hpp"
#include <algorithm>
#include <chrono>
#include <exception>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <thread>
namespace py = pybind11;
namespace {
py::object json(const nlohmann::json &j) { return py::module_::import("json").attr("loads")(j.dump()); }
nlohmann::json physical() {
    size_t free = 0, total = 0;
    gemma4::runtime_check(gemma4MemGetInfo(&free, &total), "memory stats");
    return {{"free_bytes", free}, {"total_bytes", total}, {"used_bytes", total - free}};
}
struct MemoryHarness {
    std::shared_ptr<gemma4::DeviceBuffer> placeholder, guard_reserve;
    std::shared_ptr<gemma4::Gemma4ForCausalLM> model;
    MemoryHarness(const std::string &path, size_t bytes, int cap, size_t reserve) {
        placeholder = std::make_shared<gemma4::DeviceBuffer>(bytes);
        guard_reserve = std::make_shared<gemma4::DeviceBuffer>(reserve);
        if (bytes) {
            gemma4::runtime_check(gemma4MemsetAsync(placeholder->data, 0, bytes, nullptr), "touch static placeholder");
        }
        if (reserve) {
            gemma4::runtime_check(gemma4MemsetAsync(guard_reserve->data, 0, reserve, nullptr), "touch static guard reserve");
        }
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "static placeholder ready");
        model = std::make_shared<gemma4::Gemma4ForCausalLM>(path, cap);
    }
};
} // namespace
void bind_gemma4_model_memory(py::class_<gemma4::Gemma4ForCausalLM, std::shared_ptr<gemma4::Gemma4ForCausalLM>> &c) {
    using Model = gemma4::Gemma4ForCausalLM;
    c.def("trim_memory", [](Model &m, bool release) { m.trim_multimodal(release); }, py::arg("release_dynamic") = false, py::call_guard<py::gil_scoped_release>()).def("memory_pool_stats", [](Model &m) { return json(m.memory_pool_stats()); }).def("memory_plan", [](Model &m, int cap) { return json(gemma4::make_memory_plan(m.require_decoder()->config, cap, m.require_decoder()->linear_reference).json()); }).def("memory_last_reset", [](Model &m) {nlohmann::json r;{py::gil_scoped_release release;std::lock_guard<std::recursive_mutex> l(m.require_decoder()->execution_mutex);r=m.require_decoder()->last_reset_report;}return json(r); }).def("materialize_memory_plan", [](Model &m) { m.require_decoder()->materialize_memory_plan(); }, py::call_guard<py::gil_scoped_release>()).def("reset_cache_audited", [](Model &m, int cap, py::function observer) {
        auto &d=*m.require_decoder();
        {py::gil_scoped_release release;m.clear_multimodal_request();d.reset_cache_with_observer(cap,[&](const nlohmann::json &r){py::gil_scoped_acquire acquire;observer(json(r));});} }, py::arg("new_cap"), py::arg("after_trim")).def("timed_reset_cache", [](Model &m, int cap) {
        nlohmann::json result;
        {py::gil_scoped_release release;
         auto &d=*m.require_decoder();std::lock_guard<std::recursive_mutex> lock(d.execution_mutex);
         m.clear_multimodal_request();auto before=d.memory_pool->stats();bool fast=d.kv_cache&&d.capacity==cap;
         auto start=std::chrono::steady_clock::now();d.reset_cache(cap);
         gemma4::runtime_check(gemma4StreamSynchronize(d.stream),"timed reset completion");
         double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
         auto after=d.memory_pool->stats();
         result={{"ms",ms},{"fast_path",fast},{"driver_malloc_delta",after.driver_alloc_count-before.driver_alloc_count},
                 {"driver_free_delta",after.driver_free_count-before.driver_free_count}};
        }return json(result); });
}
void bind_gemma4_memory(py::module_ &m) {
    using Pool = gemma4::MemoryPool;
    py::class_<Pool, std::shared_ptr<Pool>>(m, "Gemma4ReusableMemoryPool")
        .def(py::init([] { return gemma4::make_memory_pool(); }))
        .def("allocate", [](Pool &p, size_t n) { return reinterpret_cast<uintptr_t>(p.allocate(n)); })
        .def("deallocate", [](Pool &p, uintptr_t ptr) { p.deallocate(reinterpret_cast<void *>(ptr)); })
        .def("trimMemory", &Pool::trimMemory, py::call_guard<py::gil_scoped_release>())
        .def("stats", [](Pool &p) { return json(gemma4::pool_stats_json(p.stats())); })
        .def("exercise_threads", [](Pool &p, int count, int iterations) {
            if (count < 1 || count > 32 || iterations < 1) {
                throw std::runtime_error("invalid pool thread test");
            }
            py::gil_scoped_release release;
            std::vector<std::thread> threads;
            std::mutex errors_mutex;
            std::exception_ptr error;
            for (int t = 0; t < count; ++t) {
                threads.emplace_back([&, t] {try {for(int i=0;i<iterations;++i){void *b=p.allocate(4096*(1+(i+t)%8));p.deallocate(b);}}catch(...){std::lock_guard<std::mutex> l(errors_mutex);if(!error){error=std::current_exception();}} });
            }
            for (auto &t : threads) { t.join(); }
            if (error) {
                std::rethrow_exception(error);
            }
        });
    m.def("gemma4_physical_memory_info", [] { return json(physical()); });
    py::class_<MemoryHarness>(m, "Gemma4MemoryHarness")
        .def(py::init<const std::string &, size_t, int, size_t>(), py::arg("config_path"), py::arg("static_placeholder_bytes"), py::arg("capacity") = 16, py::arg("static_guard_reserve_bytes") = 0)
        .def("reserve_static_placeholder", [](MemoryHarness &h, size_t bytes) {
            h.placeholder.reset();
            h.placeholder = std::make_shared<gemma4::DeviceBuffer>(bytes);
            if (bytes) {
                gemma4::runtime_check(gemma4MemsetAsync(h.placeholder->data, 0, bytes, nullptr), "touch replacement static placeholder");
            }
            gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "replacement static placeholder ready");
        })
        .def("reserve_static_guard", [](MemoryHarness &h, size_t bytes) {
            h.guard_reserve = std::make_shared<gemma4::DeviceBuffer>(bytes);
            if (bytes) {
                gemma4::runtime_check(gemma4MemsetAsync(h.guard_reserve->data, 0, bytes, nullptr), "touch explicit static guard");
                gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "static guard ready");
            }
        })
        .def_readonly("model", &MemoryHarness::model)
        .def_property_readonly("static_placeholder_bytes", [](MemoryHarness &h) { return h.placeholder->bytes; })
        .def_property_readonly("static_guard_reserve_bytes", [](MemoryHarness &h) { return h.guard_reserve->bytes; });
}
#endif
