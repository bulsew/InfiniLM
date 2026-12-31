#pragma once
#include "gemma4_strict_decoder.hpp"
#include "models/infinilm_model.hpp"
#include "models/models_registry.hpp"
namespace gemma4 {
class Gemma4ForCausalLM : public infinilm::InfinilmModel {
    Gemma4Config request_config_;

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
