#pragma once
#include "gemma4_audio_encoder.hpp"
#include "gemma4_strict_decoder.hpp"
#include "gemma4_vision_encoder.hpp"
#include "models/infinilm_model.hpp"
#include "models/models_registry.hpp"
namespace gemma4 {
class Gemma4ForCausalLM : public infinilm::InfinilmModel {
    Gemma4Config request_config_;
    std::vector<std::shared_ptr<DeviceBuffer>> mm_buffers_;
    gemma4_bf16 *mm_logits_ = nullptr;
    bool multimodal_initialized_ = false;
    Gemma4Weights &weight_owner(const std::string &);

public:
    std::shared_ptr<Gemma4VisionEncoder> vision_encoder;
    std::shared_ptr<Gemma4AudioEncoder> audio_encoder;
    std::vector<std::shared_ptr<DeviceBuffer>> generation_trace;
    size_t vision_calls = 0, audio_calls = 0;
    void initialize_multimodal(const std::string &);
    std::map<std::string, std::vector<int64_t>> multimodal_expected_weights();
    void allocate_multimodal_weight(const std::string &, const std::vector<int64_t> &);
    void copy_multimodal_weight(const std::string &, uintptr_t, size_t, size_t);
    nlohmann::json multimodal_audit();
    void clear_multimodal_request();
    void trim_multimodal(bool);
    uintptr_t prefill_multimodal(const std::vector<int64_t> &, const std::vector<int> &, const std::vector<std::vector<int64_t>> &, const std::vector<std::vector<int64_t>> &);
    std::map<std::string, std::vector<float>> diagnostic_teacher_forced(
        const std::vector<int64_t> &, const std::vector<int> &,
        const std::vector<std::vector<int64_t>> &, const std::vector<std::vector<int64_t>> &,
        const std::vector<int64_t> &, bool, bool = true);
    std::vector<int64_t> decode_multimodal(int, const std::vector<int64_t> &, bool = false);
    std::vector<int64_t> generate_multimodal(const std::vector<int64_t> &, const std::vector<int> &, const std::vector<std::vector<int64_t>> &, const std::vector<std::vector<int64_t>> &, int, const std::vector<int64_t> &);

public:
    std::shared_ptr<StrictDecoder> require_decoder() const;
    void validate_audio_request(const std::vector<int64_t> &, bool audio_payload = false) const;
    std::shared_ptr<StrictDecoder> decoder;
    size_t hot_d2h_bytes = 0, hot_d2h_calls = 0;
    explicit Gemma4ForCausalLM(const std::string &, int = 512, bool metadata_only = false);
    Gemma4ForCausalLM(infinilm::runtime::Runtime &, std::shared_ptr<infinilm::config::ModelConfig>, const infinilm::engine::distributed::RankInfo &, infinilm::backends::AttentionBackend, const infinilm::layers::moe::EPConfig &);
    void reset_cache(int);
    void trim_memory() override;
    nlohmann::json memory_pool_stats() const override;
    void reset_cache(const infinilm::cache::CacheConfig *, infinilm::global_state::ForwardContext &, infinilm::backends::AttentionBackend, const infinilm::engine::distributed::RankInfo &) override;
    Output forward(const Input &, infinilm::global_state::ForwardContext &) const override;
    void process_weights_after_loading(infinilm::runtime::Runtime &, bool) override;
    uintptr_t forward_logits_at_last_token(const std::vector<int64_t> &, bool = false, uintptr_t audio_features = 0);
    std::vector<int64_t> generate(const std::vector<int64_t> &, int, const std::vector<int64_t> &, uintptr_t audio_features = 0);
};
} // namespace gemma4
