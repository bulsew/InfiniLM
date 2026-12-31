#ifdef GEMMA4_WITH_METAX
#include "gemma4_for_causal_lm.hpp"
#include "cache/base_cache.hpp"
#include "cache/kv_cache.hpp"
#include "global_state/forward_context.hpp"
#include "kernels/gemma4_audio_kernels.h"
#include "kernels/gemma4_dense_kernels.h"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <limits>
namespace gemma4 {
namespace {
class WeightNode : public infinilm::weights::ModelWeights {
public:
    void add(const std::string &key, const infinilm::runtime::Tensor &t) {
        auto dot = key.find('.');
        if (dot == std::string::npos) {
            bind_weight(key, infinilm::weights::Weight(t));
            return;
        }
        auto name = key.substr(0, dot);
        auto node = std::dynamic_pointer_cast<WeightNode>(child_weights_[name]);
        if (!node) {
            node = bind_child(name, std::make_shared<WeightNode>());
        }
        node->add(key.substr(dot + 1), t);
    }
};
} // namespace
Gemma4ForCausalLM::Gemma4ForCausalLM(const std::string &path, int cap, bool metadata_only) : request_config_(Gemma4Config::from_json(path)) {
    if (!metadata_only) {
        decoder = std::make_shared<StrictDecoder>(request_config_, cap);
    }
}
std::shared_ptr<StrictDecoder> Gemma4ForCausalLM::require_decoder() const {
    if (!decoder) {
        throw std::invalid_argument("[Gemma4Audio] metadata-only request validator has no text decoder");
    }
    return decoder;
}
void Gemma4ForCausalLM::validate_audio_request(const std::vector<int64_t> &ids, bool payload) const {
    int64_t audio = request_config_.effective_token_ids.at("audio_token_id").get<int64_t>();
    if (!request_config_.has_audio_tower && (payload || std::find(ids.begin(), ids.end(), audio) != ids.end())) {
        throw std::invalid_argument("[Gemma4Audio] audio input requested for a model without an audio tower");
    }
}
Gemma4ForCausalLM::Gemma4ForCausalLM(infinilm::runtime::Runtime &rt, std::shared_ptr<infinilm::config::ModelConfig> c, const infinilm::engine::distributed::RankInfo &rank, infinilm::backends::AttentionBackend, const infinilm::layers::moe::EPConfig &) {
    if (rt.device().type() != infinilm::runtime::Device::Type::kMetax || rt.device().index() != 0 || rank.tp_size != 1 || rank.pp_size != 1) {
        throw std::runtime_error("strict gemma4 requires single device rank on metax:0");
    }
    model_config_ = c;
    request_config_ = Gemma4Config::from_json_string(c->get_config_json().dump());
    decoder = std::make_shared<StrictDecoder>(Gemma4Config::from_json_string(c->get_config_json().dump()), 512);
    auto root = bind_child("model", std::make_shared<WeightNode>());
    for (auto &[name, shape] : decoder->weights.expected) {
        decoder->weights.allocate_weight_on_device(name, shape);
        auto &e = decoder->weights.entries.at(name);
        infinilm::runtime::Shape dims(shape.begin(), shape.end());
        auto tensor = infinilm::runtime::Tensor::from_blob(e.storage->data, dims, infinilm::runtime::DataType::kBFloat16, rt.device(), e.storage);
        if (name.rfind("model.", 0) == 0) {
            root->add(name.substr(6), tensor);
        } else {
            bind_weight(name, infinilm::weights::Weight(tensor));
        }
    }
}
void Gemma4ForCausalLM::reset_cache(int n) {
    clear_multimodal_request();
    require_decoder()->reset_cache(n);
}
void Gemma4ForCausalLM::trim_memory() { trim_multimodal(false); }
nlohmann::json Gemma4ForCausalLM::memory_pool_stats() const { return pool_stats_json(require_decoder()->memory_pool->stats()); }
void Gemma4ForCausalLM::reset_cache(const infinilm::cache::CacheConfig *cache, infinilm::global_state::ForwardContext &, infinilm::backends::AttentionBackend, const infinilm::engine::distributed::RankInfo &) {
    require_decoder();
    auto cfg = dynamic_cast<const infinilm::cache::StaticKVCacheConfig *>(cache);
    if (cache && !cfg) {
        throw std::runtime_error("[Gemma4Memory] native decoder requires static cache configuration");
    }
    if (cfg && cfg->max_batch_size() != 1) {
        throw std::runtime_error("[Gemma4Memory] native decoder requires batch size one");
    }
    size_t cap = cfg ? cfg->max_cache_len() : size_t(decoder->capacity);
    if (cap == std::numeric_limits<infinilm::runtime::Size>::max()) {
        cap = decoder->capacity;
    }
    if (cap > size_t(std::numeric_limits<int>::max())) {
        throw std::runtime_error("[Gemma4Memory] capacity exceeds integer range");
    }
    reset_cache(int(cap));
}
void Gemma4ForCausalLM::process_weights_after_loading(infinilm::runtime::Runtime &rt, bool) {
    require_decoder();
    rt.syncStream();
    for (auto &[n, e] : decoder->weights.entries) {
        e.copied = e.storage->bytes;
    }
    decoder->weights.assert_all_resident_on_metax0();
}
infinilm::InfinilmModel::Output Gemma4ForCausalLM::forward(const Input &input, infinilm::global_state::ForwardContext &fc) const {
    validate_audio_request({}, bool(input.gemma4_audio_features));
    if (!request_config_.has_audio_tower && input.input_ids && !input.input_ids->empty()) {
        auto ids = *input.input_ids;
        if (ids->dtype() != infinilm::runtime::DataType::kInt64 || ids->device().type() != infinilm::runtime::Device::Type::kMetax || !ids->is_contiguous()) {
            throw std::invalid_argument("[Gemma4Audio] device token validation requires contiguous metax INT64");
        }
        auto guard_stream = decoder ? decoder->stream : nullptr;
        DeviceBuffer flag(sizeof(int));
        int found = 0;
        runtime_check(gemma4MemsetAsync(flag.data, 0, 4, guard_stream), "audio rejection flag init");
        audio_check_ids(reinterpret_cast<const int64_t *>(ids->data()), ids->numel(), request_config_.effective_token_ids.at("audio_token_id").get<int64_t>(), static_cast<int *>(flag.data), guard_stream);
        runtime_check(gemma4MemcpyAsync(&found, flag.data, 4, gemma4MemcpyDeviceToHost, guard_stream), "audio rejection status");
        runtime_check(gemma4StreamSynchronize(guard_stream), "audio rejection decision");
        if (found) {
            throw std::invalid_argument("[Gemma4Audio] audio token in model without audio tower");
        }
    }

    if (!decoder) {
        throw std::invalid_argument("[Gemma4Audio] metadata-only model cannot execute text inference");
    }
    if (!input.input_ids || input.input_ids->empty() || input.pixel_values || input.gemma4_multimodal_payload || input.gemma4_audio_features) {
        throw std::runtime_error("strict gemma4 expects a text input_ids request");
    }
    auto &rt = fc.require_runtime();
    rt.syncStream();
    auto ids = *input.input_ids;
    if (ids->dtype() != infinilm::runtime::DataType::kInt64 || ids->device().type() != infinilm::runtime::Device::Type::kMetax || !ids->is_contiguous() || ids->ndim() != 2 || ids->size(0) != 1) {
        throw std::runtime_error("strict gemma4 input must be contiguous metax INT64 [1,T]");
    }
    auto out = decoder->forward(reinterpret_cast<const int64_t *>(ids->data()), ids->size(1), decoder->position, input.sample_all_positions);
    runtime_check(gemma4StreamSynchronize(decoder->stream), "engine forward");
    size_t rows = input.sample_all_positions ? ids->size(1) : 1;
    return {infinilm::runtime::Tensor::from_blob(out, {rows, size_t(decoder->config.vocab_size)}, infinilm::runtime::DataType::kBFloat16, rt.device(), decoder), {}};
}
uintptr_t Gemma4ForCausalLM::forward_logits_at_last_token(const std::vector<int64_t> &ids, bool all, uintptr_t audio_features) {
    validate_audio_request(ids, audio_features != 0);
    if (audio_features) {
        throw std::invalid_argument("[Gemma4Audio] encode audio separately before multimodal integration");
    }
    if (!decoder) {
        throw std::invalid_argument("[Gemma4Audio] metadata-only model cannot execute text inference");
    }
    std::lock_guard<std::recursive_mutex> lock(decoder->execution_mutex);
    if (ids.empty() || std::any_of(ids.begin(), ids.end(), [&](auto id) { return id < 0 || id >= decoder->config.vocab_size || (decoder->config.hidden_size_per_layer_input && id >= decoder->config.vocab_size_per_layer_input); })) {
        throw std::runtime_error("token index out of embedding range");
    }
    auto buf = decoder->buffer("input_ids", ids.size() * 4);
    runtime_check(gemma4MemcpyAsync(buf, ids.data(), ids.size() * 8, gemma4MemcpyHostToDevice, decoder->stream), "upload token IDs");
    auto logits = decoder->forward(reinterpret_cast<int64_t *>(buf), ids.size(), decoder->position, all);
    runtime_check(gemma4StreamSynchronize(decoder->stream), "complete forward");
    return reinterpret_cast<uintptr_t>(logits);
}
std::vector<int64_t> Gemma4ForCausalLM::generate(const std::vector<int64_t> &ids, int max_new, const std::vector<int64_t> &eos, uintptr_t audio_features) {
    validate_audio_request(ids, audio_features != 0);
    if (audio_features) {
        throw std::invalid_argument("[Gemma4Audio] encode audio separately before multimodal integration");
    }
    if (!decoder) {
        throw std::invalid_argument("[Gemma4Audio] metadata-only model cannot execute generation");
    }
    std::lock_guard<std::recursive_mutex> lock(decoder->execution_mutex);
    if (max_new < 0 || ids.size() + max_new > size_t(decoder->capacity)) {
        throw std::runtime_error("generation exceeds linear cache capacity");
    }
    clear_multimodal_request();
    decoder->reset_cursor_only();
    decoder->probes_enabled = false;
    hot_d2h_bytes = hot_d2h_calls = 0;
    std::vector<int64_t> result;
    if (!max_new) {
        return result;
    }
    auto log = reinterpret_cast<gemma4_bf16 *>(forward_logits_at_last_token(ids));
    auto token = decoder->buffer("next_token", 4);
    for (int step = 0; step < max_new; ++step) {
        dense_argmax(log, reinterpret_cast<int64_t *>(token), decoder->config.vocab_size, decoder->stream);
        int64_t next;
        runtime_check(gemma4MemcpyAsync(&next, token, 8, gemma4MemcpyDeviceToHost, decoder->stream), "decode control token");
        runtime_check(gemma4StreamSynchronize(decoder->stream), "decode token complete");
        hot_d2h_bytes += 8;
        ++hot_d2h_calls;
        result.push_back(next);
        if (std::find(eos.begin(), eos.end(), next) != eos.end() || step + 1 == max_new) {
            break;
        }
        // Feed the selected token directly on device, without a Python round trip.
        log = decoder->forward(reinterpret_cast<int64_t *>(token), 1, decoder->position, false);
    }
    return result;
}
} // namespace gemma4
namespace {
std::shared_ptr<infinilm::config::ModelConfig> validate_gemma4(std::shared_ptr<infinilm::config::ModelConfig> c) {
    (void)gemma4::Gemma4Config::from_json_string(c->get_config_json().dump());
    return c;
}
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4, gemma4::Gemma4ForCausalLM, validate_gemma4);
} // namespace

#endif
