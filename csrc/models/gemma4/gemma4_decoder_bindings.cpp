#ifdef GEMMA4_WITH_METAX
#include "gemma4_for_causal_lm.hpp"
#include "global_state/forward_context.hpp"
#include "runtime/runtime.hpp"
#include "kernels/gemma4_cache_kernels.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
namespace {
template <class F>
nlohmann::json memory_snapshot(gemma4::StrictDecoder &d, F f) {
    py::gil_scoped_release release;
    std::lock_guard<std::recursive_mutex> lock(d.execution_mutex);
    return f();
}
} // namespace
void bind_gemma4_model_memory(py::class_<gemma4::Gemma4ForCausalLM, std::shared_ptr<gemma4::Gemma4ForCausalLM>> &);
void bind_gemma4_decoder(py::module_ &m) {
    m.def("gemma4_cache_read_chronological", [](uintptr_t k, uintptr_t v, uintptr_t positions,
          uintptr_t out_k, uintptr_t out_v, uintptr_t out_positions, int N, int K, int D, int first, int slots) {
        gemma4::cache_read_chronological(reinterpret_cast<const gemma4_bf16 *>(k), reinterpret_cast<const gemma4_bf16 *>(v),
            reinterpret_cast<const int32_t *>(positions), reinterpret_cast<gemma4_bf16 *>(out_k), reinterpret_cast<gemma4_bf16 *>(out_v),
            reinterpret_cast<int32_t *>(out_positions), N, K, D, first, slots, nullptr);
        gemma4::runtime_check(gemma4StreamSynchronize(nullptr), "chronological KV verification");
    }, py::call_guard<py::gil_scoped_release>());
    m.def("gemma4_factory_registered", [] { return infinilm::models::get_causal_lm_model_map().count("gemma4") == 1; });
    m.def("gemma4_factory_smoke", [](const std::string &path) {
        auto parsed = gemma4::Gemma4Config::from_json(path);
        auto config = std::make_shared<infinilm::config::ModelConfig>(parsed.raw_config);
        auto runtime = infinilm::runtime::Runtime::create({infinilm::runtime::Device::Type::kMetax, 0});
        infinilm::engine::distributed::RankInfo rank(runtime->device());
        auto model = infinilm::models::get_causal_lm_model_map().at("gemma4")(config, *runtime, rank, infinilm::backends::AttentionBackend::STATIC_ATTN, {}, false);
        if (!std::dynamic_pointer_cast<gemma4::Gemma4ForCausalLM>(model)) {
            throw std::runtime_error("wrong gemma4 factory type");
        }
        return model->state_dict_keys().size();
    });
    auto model_class = py::class_<gemma4::Gemma4ForCausalLM, std::shared_ptr<gemma4::Gemma4ForCausalLM>>(m, "Gemma4ForCausalLM");
    model_class
        .def(py::init<const std::string &, int, bool>(), py::arg("config_path"), py::arg("max_seq_len") = 512, py::arg("metadata_only") = false)
        .def("expected_weights", [](gemma4::Gemma4ForCausalLM &m) { return m.require_decoder()->weights.expected; })
        .def("allocate_weight_on_device", [](gemma4::Gemma4ForCausalLM &m, std::string n, std::vector<int64_t> s) { m.require_decoder()->weights.allocate_weight_on_device(n, s); })
        .def("copy_weight_slice_h2d", [](gemma4::Gemma4ForCausalLM &m, std::string n, uintptr_t ptr, size_t off, size_t bytes) { m.require_decoder()->weights.copy_weight_slice_h2d(n, ptr, off, bytes); })
        .def("assert_all_resident_on_metax0", [](gemma4::Gemma4ForCausalLM &m) { m.require_decoder()->weights.assert_all_resident_on_metax0(); })
        .def("audit", [](gemma4::Gemma4ForCausalLM &m) { return py::module_::import("json").attr("loads")(([&] {auto a=m.require_decoder()->weights.audit();auto e=reinterpret_cast<uintptr_t>(m.require_decoder()->weights.get("model.language_model.embed_tokens.weight"));a["embedding_ptr"]=e;a["lm_head_ptr"]=reinterpret_cast<uintptr_t>(m.require_decoder()->weights.get(m.require_decoder()->config.tie_word_embeddings?"model.language_model.embed_tokens.weight":"lm_head.weight"));return a.dump(); })()); })
        .def("reset_cache", py::overload_cast<int>(&gemma4::Gemma4ForCausalLM::reset_cache))
        .def("enable_probes", [](gemma4::Gemma4ForCausalLM &m, bool yes) {m.require_decoder()->probes_enabled=yes;m.require_decoder()->probes.clear();m.require_decoder()->probe_owners.clear(); })
        .def("set_diagnostic_detail_layer", [](gemma4::Gemma4ForCausalLM &m, int layer) {
            auto d = m.require_decoder();
            std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
            if (layer < -1 || layer >= d->config.num_hidden_layers) throw std::invalid_argument("invalid diagnostic layer");
            d->diagnostic_detail_layer = layer;
        })
        .def("rope_table_views", [](gemma4::Gemma4ForCausalLM &m) {
            auto d = m.require_decoder();
            std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
            std::map<std::string, std::pair<uintptr_t, std::vector<int64_t>>> result;
            for (auto &s : d->config.layer_specs) {
                result["cos." + s.layer_type] = {reinterpret_cast<uintptr_t>(d->cosines.at(s.layer_type)->data), {d->capacity, s.head_dim}};
                result["sin." + s.layer_type] = {reinterpret_cast<uintptr_t>(d->sines.at(s.layer_type)->data), {d->capacity, s.head_dim}};
            }
            return result;
        })
        .def("forward_logits_at_last_token", &gemma4::Gemma4ForCausalLM::forward_logits_at_last_token, py::arg("ids"), py::arg("all_logits") = false, py::arg("audio_features") = 0, py::call_guard<py::gil_scoped_release>())
        .def("generate", &gemma4::Gemma4ForCausalLM::generate, py::arg("ids"), py::arg("max_new_tokens") = 16, py::arg("eos_token_ids") = std::vector<int64_t>{}, py::arg("audio_features") = 0, py::call_guard<py::gil_scoped_release>())
        .def("probe_views", [](gemma4::Gemma4ForCausalLM &m) {py::dict d;for(auto&[n,t]:m.require_decoder()->probes){d[py::str(n)]=py::make_tuple(reinterpret_cast<uintptr_t>(t.data),t.shape);
}return d; })
        .def("attention_workspace_audit", [](gemma4::Gemma4ForCausalLM &m) {
            auto decoder = m.require_decoder();
            return py::module_::import("json").attr("loads")(memory_snapshot(*decoder, [&] {
                auto audit = decoder->eager_attention->audit();
                audit["chronological_kv_scratch_bytes"] = decoder->chronological_kv_workspace_bytes();
                audit["chronological_kv_peak_bytes"] = decoder->chronological_kv_peak_bytes;
                audit["chronological_view_shares_score_arena"] = true;
                audit["total_peak_with_chronological_view_bytes"] = audit["peak_workspace_bytes"];
                return audit;
            }).dump());
        })
        .def("cache_audit", [](gemma4::Gemma4ForCausalLM &m) { return py::module_::import("json").attr("loads")(memory_snapshot(*m.require_decoder(), [&] { return m.require_decoder()->kv_cache ? m.require_decoder()->kv_cache->audit() : nlohmann::json{{"active", false}, {"max_cache_len", 0}}; }).dump()); })
        .def("reset_cursor_only", [](gemma4::Gemma4ForCausalLM &m) { m.clear_multimodal_request(); m.require_decoder()->reset_cursor_only(); })
        .def("set_linear_reference", [](gemma4::Gemma4ForCausalLM &m, bool yes) { m.require_decoder()->set_linear_reference(yes); })
        .def("cache_pointer_audit", [](gemma4::Gemma4ForCausalLM &m) {py::list rows;auto audit=memory_snapshot(*m.require_decoder(),[&]{return m.require_decoder()->kv_cache?m.require_decoder()->kv_cache->audit():nlohmann::json{{"layers",nlohmann::json::array()}};});for(auto&r:audit["layers"]){py::dict d;d["layer"]=r["layer_idx"].get<int>();d["source"]=r["source"].get<int>();d["owns_kv"]=r["owns_kv"].get<bool>();d["k_ptr"]=r["k_ptr"].get<uintptr_t>();d["v_ptr"]=r["v_ptr"].get<uintptr_t>();rows.append(d);}return rows; })
        .def("decode_copy_audit", [](gemma4::Gemma4ForCausalLM &m) {py::dict d;d["d2h_bytes"]=m.hot_d2h_bytes;d["d2h_calls"]=m.hot_d2h_calls;return d; })
        .def("attention_test", [](gemma4::Gemma4ForCausalLM &m, int layer, uintptr_t x, int T) {auto&s=m.require_decoder()->config.layer_specs.at(layer);return reinterpret_cast<uintptr_t>(m.require_decoder()->attention(s,reinterpret_cast<gemma4_bf16*>(x),T,0)); });
    model_class.def("forward_audio_request", [](gemma4::Gemma4ForCausalLM &m, uintptr_t ids, int T, uintptr_t features) {
        infinilm::InfinilmModel::Input input;
        auto device=infinilm::runtime::Device{infinilm::runtime::Device::Type::kMetax,0};
        input.input_ids=infinilm::runtime::Tensor::from_blob(reinterpret_cast<void*>(ids),{1,size_t(T)},infinilm::runtime::DataType::kInt64,device);
        if(features){input.gemma4_audio_features=infinilm::runtime::Tensor::from_blob(reinterpret_cast<void*>(features),{1,1,128},infinilm::runtime::DataType::kFloat32,device);
}
        infinilm::global_state::ForwardContext context;
        (void)m.forward(input,context); }, py::arg("input_ids"), py::arg("length"), py::arg("audio_features") = 0);
    model_class.def("initialize_multimodal", &gemma4::Gemma4ForCausalLM::initialize_multimodal)
        .def("diagnostic_teacher_forced", &gemma4::Gemma4ForCausalLM::diagnostic_teacher_forced,
             "Offline export of pre/post-softcap BF16 logits, represented exactly as FP32 values. Performs diagnostic D2H copies.",
             py::arg("ids"), py::arg("mm_types"), py::arg("images"), py::arg("audios"),
             py::arg("prefix_gen_ids"), py::arg("cached") = true, py::arg("fixed_full_geometry") = true, py::call_guard<py::gil_scoped_release>())
        .def("multimodal_expected_weights", &gemma4::Gemma4ForCausalLM::multimodal_expected_weights)
        .def("allocate_multimodal_weight", &gemma4::Gemma4ForCausalLM::allocate_multimodal_weight)
        .def("copy_multimodal_weight", &gemma4::Gemma4ForCausalLM::copy_multimodal_weight)
        .def("multimodal_audit", [](gemma4::Gemma4ForCausalLM &m) { return py::module_::import("json").attr("loads")(m.multimodal_audit().dump()); })
        .def("prefill_multimodal", &gemma4::Gemma4ForCausalLM::prefill_multimodal, py::arg("ids"), py::arg("mm_types"), py::arg("images"), py::arg("audios"), py::call_guard<py::gil_scoped_release>())
        .def("decode_multimodal", &gemma4::Gemma4ForCausalLM::decode_multimodal, py::arg("max_new_tokens"), py::arg("eos_token_ids") = std::vector<int64_t>{}, py::arg("record_trace") = false, py::call_guard<py::gil_scoped_release>())
        .def("generate_multimodal", &gemma4::Gemma4ForCausalLM::generate_multimodal, py::arg("ids"), py::arg("mm_types"), py::arg("images"), py::arg("audios"), py::arg("max_new_tokens"), py::arg("eos_token_ids") = std::vector<int64_t>{}, py::call_guard<py::gil_scoped_release>())
        .def("generation_trace_views", [](gemma4::Gemma4ForCausalLM &m) {std::vector<std::pair<uintptr_t,size_t>>out;for(auto&b:m.generation_trace){out.emplace_back(reinterpret_cast<uintptr_t>(b->data),b->bytes);
}return out; });
    bind_gemma4_model_memory(model_class);
}
#endif
