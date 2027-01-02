#ifdef GEMMA4_WITH_METAX
#include "gemma4_for_causal_lm.hpp"
#include "kernels/gemma4_dense_kernels.h"
#include <algorithm>
#include <cstring>
namespace gemma4 {
std::map<std::string, std::vector<float>> Gemma4ForCausalLM::diagnostic_teacher_forced(
    const std::vector<int64_t> &ids, const std::vector<int> &types,
    const std::vector<std::vector<int64_t>> &images, const std::vector<std::vector<int64_t>> &audios,
    const std::vector<int64_t> &prefix, bool cached, bool fixed_full_geometry) {
    auto d = require_decoder();
    std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
    if (ids.size() + prefix.size() > size_t(d->capacity)) {
        throw std::invalid_argument("[Gemma4Diagnostic] prefix exceeds capacity");
    }
    for (auto id : prefix) {
        if (id < 0 || id >= d->config.vocab_size ||
            (d->config.hidden_size_per_layer_input && id >= d->config.vocab_size_per_layer_input)) {
            throw std::invalid_argument("[Gemma4Diagnostic] invalid teacher-forced token");
        }
    }
    struct FlagGuard {
        bool &flag;
        bool previous;
        explicit FlagGuard(bool &f) : flag(f), previous(f) { flag = true; }
        ~FlagGuard() { flag = previous; }
    } guard(d->diagnostic_logits_enabled);
    struct GeometryGuard {
        StrictDecoder &decoder;
        int prompt, total;
        GeometryGuard(StrictDecoder &d, int p, int t) : decoder(d), prompt(d.diagnostic_prompt_rows), total(d.diagnostic_total_rows) {
            decoder.diagnostic_prompt_rows = p;
            decoder.diagnostic_total_rows = t;
            decoder.diagnostic_forward_calls = 0;
        }
        ~GeometryGuard() {
            decoder.diagnostic_prompt_rows = prompt;
            decoder.diagnostic_total_rows = total;
        }
    } geometry(*d, !cached && fixed_full_geometry ? int(ids.size()) : 0, int(ids.size() + prefix.size()));
    auto full_ids = ids;
    auto full_types = types;
    if (!cached) {
        full_ids.insert(full_ids.end(), prefix.begin(), prefix.end());
        if (!full_types.empty()) full_types.resize(full_ids.size(), 0);
    }
    prefill_multimodal(full_ids, full_types, images, audios);
    auto logits = mm_logits_;
    if (cached) {
        auto token = d->buffer("diagnostic_teacher_token", 4);
        for (auto id : prefix) {
            runtime_check(gemma4MemcpyAsync(token, &id, 8, gemma4MemcpyHostToDevice, d->stream),
                          "offline teacher-forced token");
            // The loop-local host scalar must remain alive until its transfer completes.
            runtime_check(gemma4StreamSynchronize(d->stream), "offline teacher token ready");
            logits = d->forward(reinterpret_cast<const int64_t *>(token), 1, d->position, false);
        }
    }
    std::map<std::string, std::vector<float>> result;
    result["execution"] = {float(d->diagnostic_forward_calls), float(ids.size()), float(prefix.size()),
                           float(!cached && fixed_full_geometry)};
    for (auto name : {"before_softcap", "after_softcap"}) {
        auto ptr = std::string(name) == "before_softcap" ? d->work.at("diagnostic_before_softcap")->bf() : logits;
        std::vector<uint16_t> bits(d->config.vocab_size);
        runtime_check(gemma4MemcpyAsync(bits.data(), ptr, bits.size() * 2,
                                       gemma4MemcpyDeviceToHost, d->stream), "offline full-vocabulary export");
        runtime_check(gemma4StreamSynchronize(d->stream), "offline logits ready");
        auto &values = result[name];
        values.resize(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) {
            uint32_t expanded = uint32_t(bits[i]) << 16;
            std::memcpy(&values[i], &expanded, sizeof(float));
        }
    }
    mm_logits_ = nullptr;
    return result;
}
void Gemma4ForCausalLM::initialize_multimodal(const std::string &path) {
    auto d = require_decoder();
    std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
    if (multimodal_initialized_) {
        throw std::invalid_argument("[Gemma4Multimodal] towers already initialized");
    }
    if (Gemma4Config::from_json(path).raw_config != request_config_.raw_config) {
        throw std::invalid_argument("[Gemma4Multimodal] tower configuration differs");
    }
    if (request_config_.has_vision_tower) {
        vision_encoder = std::make_shared<Gemma4VisionEncoder>(path);
    }
    if (request_config_.has_audio_tower) {
        audio_encoder = std::make_shared<Gemma4AudioEncoder>(path);
    }
    multimodal_initialized_ = true;
}
Gemma4Weights &Gemma4ForCausalLM::weight_owner(const std::string &n) {
    auto d = require_decoder();
    if (d->weights.expected.count(n)) {
        return d->weights;
    }
    if (vision_encoder && vision_encoder->weights.expected.count(n)) {
        return vision_encoder->weights;
    }
    if (audio_encoder && audio_encoder->weights.expected.count(n)) {
        return audio_encoder->weights;
    }
    throw std::invalid_argument("[Gemma4Multimodal] unknown weight: " + n);
}
std::map<std::string, std::vector<int64_t>> Gemma4ForCausalLM::multimodal_expected_weights() {
    auto result = require_decoder()->weights.expected;
    if (vision_encoder) {
        result.insert(vision_encoder->weights.expected.begin(), vision_encoder->weights.expected.end());
    }
    if (audio_encoder) {
        result.insert(audio_encoder->weights.expected.begin(), audio_encoder->weights.expected.end());
    }
    return result;
}
void Gemma4ForCausalLM::allocate_multimodal_weight(const std::string &n, const std::vector<int64_t> &s) { weight_owner(n).allocate_weight_on_device(n, s); }
void Gemma4ForCausalLM::copy_multimodal_weight(const std::string &n, uintptr_t p, size_t o, size_t b) { weight_owner(n).copy_weight_slice_h2d(n, p, o, b); }
nlohmann::json Gemma4ForCausalLM::multimodal_audit() {
    auto d = require_decoder();
    std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
    d->weights.assert_all_resident_on_metax0();
    auto text = d->weights.audit();
    nlohmann::json v = nullptr, a = nullptr;
    size_t tensors = text["metax0_tensors"].get<size_t>(), bytes = text["device_bytes"].get<size_t>();
    if (vision_encoder) {
        vision_encoder->weights.assert_all_resident_on_metax0();
        v = vision_encoder->audit();
        tensors += v["weights"]["metax0_tensors"].get<size_t>();
        bytes += v["weights"]["device_bytes"].get<size_t>();
    }
    if (audio_encoder) {
        audio_encoder->weights.assert_all_resident_on_metax0();
        a = audio_encoder->audit();
        tensors += a["weights"]["metax0_tensors"].get<size_t>();
        bytes += a["weights"]["device_bytes"].get<size_t>();
    }
    return {{"text", text}, {"vision", v}, {"audio", a}, {"active_weights", tensors}, {"device_bytes", bytes}, {"cpu_tensors", 0}, {"vision_encoder_call_count", vision_calls}, {"audio_encoder_call_count", audio_calls}, {"text_rope_buffers", d->cosines.size() + d->sines.size()}, {"vision_rope_buffers", vision_encoder ? 1 : 0}, {"audio_frequency_buffers", audio_encoder ? 1 : 0}, {"request_buffers", mm_buffers_.size()}, {"decode_trace_buffers", generation_trace.size()}, {"chronological_kv_scratch_bytes", d->chronological_kv_workspace_bytes()}, {"chronological_kv_peak_bytes", d->chronological_kv_peak_bytes}, {"image_overlay_enabled", request_config_.use_bidirectional_attention.value_or("") == "vision"}};
}
void Gemma4ForCausalLM::clear_multimodal_request() {
    auto d = require_decoder();
    std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
    runtime_check(gemma4StreamSynchronize(d->stream), "release multimodal request");
    d->image_groups = nullptr;
    mm_logits_ = nullptr;
    mm_buffers_.clear();
    generation_trace.clear();
}
void Gemma4ForCausalLM::trim_multimodal(bool release) {
    auto d = require_decoder();
    std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
    clear_multimodal_request();
    if (vision_encoder) {
        vision_encoder->trim_memory();
    }
    if (audio_encoder) {
        audio_encoder->trim_memory();
    }
    d->trim_memory(release);
}
uintptr_t Gemma4ForCausalLM::prefill_multimodal(const std::vector<int64_t> &ids, const std::vector<int> &types, const std::vector<std::vector<int64_t>> &images, const std::vector<std::vector<int64_t>> &audios) {
    validate_audio_request(ids, !audios.empty());
    auto d = require_decoder();
    std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
    if (!multimodal_initialized_) {
        throw std::invalid_argument("[Gemma4Multimodal] initialize and load all configured towers first");
    }
    if (ids.empty() || ids.size() > size_t(d->capacity) || (!types.empty() && types.size() != ids.size())) {
        throw std::invalid_argument("[Gemma4Multimodal] invalid request geometry");
    }
    const int T = ids.size(), H = d->config.hidden_size;
    auto image = request_config_.effective_token_ids.at("image_token_id").get<int64_t>();
    auto audio = request_config_.effective_token_ids.at("audio_token_id").get<int64_t>();
    auto video = request_config_.effective_token_ids.at("video_token_id").get<int64_t>();
    std::vector<int32_t> iv, av;
    for (int i = 0; i < T; ++i) {
        auto id = ids[i];
        if (id == image) {
            iv.push_back(i);
        } else if (id == audio) {
            av.push_back(i);
        } else if (id == video) {
            throw std::invalid_argument("[Gemma4Multimodal] video requests are not supported");
        } else if (id < 0 || id >= d->config.vocab_size || (d->config.hidden_size_per_layer_input && id >= d->config.vocab_size_per_layer_input)) {
            throw std::invalid_argument("[Gemma4Multimodal] token outside embedding vocabulary");
        }
    }
    size_t ni = 0, na = 0;
    if ((!images.empty() || !iv.empty()) && !vision_encoder) {
        throw std::invalid_argument("[Gemma4Multimodal] model has no initialized vision tower");
    }
    if ((!audios.empty() || !av.empty()) && !audio_encoder) {
        throw std::invalid_argument("[Gemma4Audio] model has no initialized audio tower");
    }
    for (auto &i : images) {
        if (i.size() != 5 || !i[0] || !i[1] || i[2] < 1 || i[3] < 1 || i[4] < 1 || i[3] * i[4] > i[2] || i[3] % 3 || i[4] % 3) {
            throw std::invalid_argument("[Gemma4Multimodal] invalid image geometry");
        }
        ni += i[3] * i[4] / 9;
    }
    for (auto &a : audios) {
        if (a.size() != 3 || !a[0] || a[1] < 1 || a[2] < 1 || a[2] > a[1] || a[1] > 10000) {
            throw std::invalid_argument("[Gemma4Audio] invalid input geometry");
        }
        na += (a[2] + 3) / 4;
    }
    if (ni != iv.size() || na != av.size()) {
        throw std::invalid_argument("[Gemma4Multimodal] placeholder count differs from encoder output count");
    }
    clear_multimodal_request();
    d->reset_cursor_only();
    vision_calls = audio_calls = 0;
    if (audio_encoder) {
        audio_encoder->encode_call_count(true);
    }
    auto alloc = [&](size_t bytes) {auto b=std::make_shared<DeviceBuffer>(bytes,d->memory_pool);mm_buffers_.push_back(b);return b; };
    auto tokens = alloc(size_t(T) * 8);
    runtime_check(gemma4MemcpyAsync(tokens->data, ids.data(), tokens->bytes, gemma4MemcpyHostToDevice, d->stream), "multimodal token IDs");
    std::vector<ScatterRows> parts;
    if (ni) {
        auto soft = alloc(ni * H * 2), dst = alloc(ni * 4);
        runtime_check(gemma4MemcpyAsync(dst->data, iv.data(), dst->bytes, gemma4MemcpyHostToDevice, d->stream), "vision scatter indices");
        size_t offset = 0;
        for (auto &i : images) {
            vision_encoder->encode(reinterpret_cast<const float *>(i[0]), reinterpret_cast<const int32_t *>(i[1]), soft->bf() + offset * H, i[2], i[3], i[4], d->stream, nullptr, images.size());
            ++vision_calls;
            offset += i[3] * i[4] / 9;
            vision_encoder->trim_memory();
        }
        parts.push_back({soft->bf(), static_cast<const int32_t *>(dst->data), int(ni)});
    }
    if (na) {
        auto soft = alloc(na * H * 2), dst = alloc(na * 4);
        runtime_check(gemma4MemcpyAsync(dst->data, av.data(), dst->bytes, gemma4MemcpyHostToDevice, d->stream), "audio scatter indices");
        size_t offset = 0;
        for (auto &a : audios) {
            audio_encoder->encode(reinterpret_cast<const float *>(a[0]), soft->bf() + offset * H, a[1], a[2], d->stream);
            ++audio_calls;
            offset += (a[2] + 3) / 4;
            audio_encoder->trim_memory();
        }
        parts.push_back({soft->bf(), static_cast<const int32_t *>(dst->data), int(na)});
    }
    if (request_config_.use_bidirectional_attention.value_or("") == "vision" && !types.empty()) {
        std::vector<int32_t> groups(d->capacity, 0);
        int group = 0;
        bool prev = false;
        for (int i = 0; i < T; ++i) {
            bool on = types[i] == 1 || types[i] == 2;
            if (on && !prev) {
                ++group;
            }
            groups[i] = on ? group : 0;
            prev = on;
        }
        auto b = alloc(groups.size() * 4);
        runtime_check(gemma4MemcpyAsync(b->data, groups.data(), b->bytes, gemma4MemcpyHostToDevice, d->stream), "image block group metadata");
        runtime_check(gemma4StreamSynchronize(d->stream), "image groups ready");
        d->image_groups = static_cast<int32_t *>(b->data);
    }
    mm_logits_ = d->forward(static_cast<const int64_t *>(tokens->data), T, 0, false, &parts);
    runtime_check(gemma4StreamSynchronize(d->stream), "multimodal prefill complete");
    return reinterpret_cast<uintptr_t>(mm_logits_);
}
std::vector<int64_t> Gemma4ForCausalLM::decode_multimodal(int count, const std::vector<int64_t> &eos, bool trace) {
    auto d = require_decoder();
    std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
    if (!mm_logits_ || count < 0 || d->position + count > d->capacity) {
        throw std::invalid_argument("[Gemma4Multimodal] missing prefill or generation exceeds capacity");
    }
    hot_d2h_bytes = hot_d2h_calls = 0;
    generation_trace.clear();
    std::vector<int64_t> out;
    auto token = d->buffer("next_token", 4);
    auto logits = mm_logits_;
    for (int i = 0; i < count; ++i) {
        if (trace) {
            auto b = std::make_shared<DeviceBuffer>(size_t(d->config.vocab_size) * 2, d->memory_pool);
            runtime_check(gemma4MemcpyAsync(b->data, logits, b->bytes, gemma4MemcpyDeviceToDevice, d->stream), "generation diagnostic logits");
            generation_trace.push_back(b);
        }
        dense_argmax(logits, reinterpret_cast<int64_t *>(token), d->config.vocab_size, d->stream);
        int64_t next;
        runtime_check(gemma4MemcpyAsync(&next, token, 8, gemma4MemcpyDeviceToHost, d->stream), "multimodal decode token");
        runtime_check(gemma4StreamSynchronize(d->stream), "multimodal token ready");
        hot_d2h_bytes += 8;
        ++hot_d2h_calls;
        out.push_back(next);
        if (std::find(eos.begin(), eos.end(), next) != eos.end() || i + 1 == count) {
            break;
        }
        logits = d->forward(reinterpret_cast<const int64_t *>(token), 1, d->position, false);
    }
    mm_logits_ = nullptr;
    return out;
}
std::vector<int64_t> Gemma4ForCausalLM::generate_multimodal(const std::vector<int64_t> &ids, const std::vector<int> &types, const std::vector<std::vector<int64_t>> &images, const std::vector<std::vector<int64_t>> &audios, int count, const std::vector<int64_t> &eos) {
    auto d = require_decoder();
    std::lock_guard<std::recursive_mutex> lock(d->execution_mutex);
    if (count < 0 || ids.size() + size_t(count) > size_t(d->capacity)) {
        throw std::invalid_argument("[Gemma4Multimodal] generation exceeds capacity");
    }
    prefill_multimodal(ids, types, images, audios);
    return decode_multimodal(count, eos);
}
} // namespace gemma4
#endif
