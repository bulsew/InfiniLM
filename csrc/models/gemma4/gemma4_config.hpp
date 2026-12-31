#pragma once

#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace gemma4 {
struct LayerSpec {
    int layer_idx = 0;
    std::string layer_type;
    bool is_sliding = false;
    std::optional<int> sliding_window;
    int num_q_heads = 0, num_kv_heads = 0, head_dim = 0;
    double rope_theta = 0, partial_rotary_factor = 1, rope_factor = 1;
    std::string rope_type;
    int rotary_half_pairs = 0;
    // Rotation pairs j with j + head_dim/2, not a contiguous prefix of size 2*N.
    int rotary_first_start = 0, rotary_second_start = 0;
    double attn_scaling = 1;
    bool attention_k_eq_v = false, owns_kv = true;
    bool has_k_proj = true, has_v_proj = true;
    int kv_source_layer_idx = 0;
    std::string kv_sharing_mode;
    int ffn_intermediate_size = 0;
    bool has_ple = false;
    int ple_dim = 0;
    bool has_moe = false;
    int num_experts = 0, top_k_experts = 0, moe_intermediate_size = 0;
    std::string hidden_activation;
    double rms_norm_eps = 0;
    nlohmann::json rope_parameters;
    nlohmann::json to_json() const;
};

struct VisionConfig {
    int hidden_size=768, intermediate_size=3072, num_hidden_layers=16;
    int num_attention_heads=12, num_key_value_heads=12, head_dim=64;
    int patch_size=16, pooling_kernel_size=3, position_embedding_size=10240;
    int global_head_dim=64;
    int max_position_embeddings=131072, default_output_length=280;
    bool use_clipped_linears=false, standardize=false, attention_bias=false;
    double rms_norm_eps=1e-6, rope_theta=100, attention_dropout=0, initializer_range=.02;
    std::string hidden_activation="gelu_pytorch_tanh", rope_type="axial";
    static VisionConfig from_json(const nlohmann::json &);
    nlohmann::json to_json() const;
};
struct AudioConfig {
    int hidden_size=1024, num_hidden_layers=12, num_attention_heads=8;
    int conv_kernel_size=5, attention_chunk_size=12, attention_context_left=13, attention_context_right=0;
    int output_proj_dims=1536;
    std::vector<int> subsampling_conv_channels{128,32};
    double residual_weight=.5, attention_logit_cap=50., attention_invalid_logits_value=-1e9;
    double rms_norm_eps=1e-6, gradient_clipping=1e10, initializer_range=.02;
    bool use_clipped_linears=true;
    std::string hidden_act="silu";
    static AudioConfig from_json(const nlohmann::json &);
    nlohmann::json to_json() const;
};
struct Gemma4Config {
    std::optional<VisionConfig> vision;
    std::optional<AudioConfig> audio;

    int hidden_size = 0, vocab_size = 0, num_hidden_layers = 0;
    int intermediate_size = 0, max_position_embeddings = 0;
    int num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0, global_head_dim = 0;
    std::optional<int> num_global_key_value_heads;
    int num_kv_shared_layers = 0;
    int hidden_size_per_layer_input = 0, vocab_size_per_layer_input = 0;
    bool attention_k_eq_v = false, enable_moe_block = false, use_double_wide_mlp = false;
    int num_experts = 0, top_k_experts = 0, moe_intermediate_size = 0;
    bool attention_bias = false, tie_word_embeddings = true;
    std::string hidden_activation;
    double rms_norm_eps = 0;
    std::optional<double> final_logit_softcapping;
    std::optional<std::string> use_bidirectional_attention;
    bool has_vision_tower = false, has_audio_tower = false;
    nlohmann::json text_config, vision_config, audio_config;
    // Keep top-level and text token IDs distinct; the former may be lists/null.
    nlohmann::json special_token_ids, text_token_ids, effective_token_ids;
    nlohmann::json raw_config;
    std::vector<LayerSpec> layer_specs;

    static Gemma4Config from_json(const std::string &config_json_path);
    static Gemma4Config from_json_string(const std::string &text);
    nlohmann::json to_json() const;
};
} // namespace gemma4
