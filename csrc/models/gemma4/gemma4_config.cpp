#include "gemma4_config.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace gemma4 {
namespace {
using Json = nlohmann::json;
[[noreturn]] void fail(const std::string &message) {
    throw std::runtime_error("[Gemma4Config] " + message);
}
int integer(const Json &j, const char *key, int lower = 1) {
    if (!j.contains(key) || !j.at(key).is_number_integer()) fail(std::string(key) + " must be an integer");
    const auto value = j.at(key).get<int64_t>();
    if (value < lower || value > std::numeric_limits<int>::max()) fail(std::string(key) + " is out of range");
    return static_cast<int>(value);
}
double positive(const Json &j, const char *key) {
    if (!j.contains(key) || !j.at(key).is_number()) fail(std::string(key) + " must be numeric");
    const auto value = j.at(key).get<double>();
    if (!std::isfinite(value) || value <= 0) fail(std::string(key) + " must be finite and positive");
    return value;
}
void defaults(Json &j, const Json &values) {
    for (auto it = values.begin(); it != values.end(); ++it) if (!j.contains(it.key())) j[it.key()] = it.value();
}
int optional_count(const Json &j, const char *key) {
    return !j.contains(key) || j.at(key).is_null() ? 0 : integer(j, key);
}
void token(const Json &value, const std::string &key) {
    if (value.is_null()) return;
    if (value.is_number_integer() && value.get<int64_t>() >= 0) return;
    if (key == "eos_token_id" && value.is_array() && !value.empty()) {
        for (const auto &v : value) token(v, "eos_entry");
        return;
    }
    fail(key + " must be a nonnegative token ID, null, or an EOS list");
}
Json tower(const Json &root, const char *key, const Json &fallback) {
    if (!root.contains(key) || root.at(key).is_null()) return nullptr;
    auto j = root.at(key);
    if (!j.is_object()) fail(std::string(key) + " must be an object or null");
    defaults(j, fallback);
    for (const auto *field : {"hidden_size", "num_hidden_layers", "num_attention_heads"}) integer(j, field);
    positive(j, "rms_norm_eps");
    return j;
}
Gemma4Config parse(const Json &root) {
    if (!root.is_object() || root.value("model_type", std::string{}) != "gemma4") fail("model_type must be gemma4");
    if (root.contains("layer_specs")) fail("layer_specs is derived; supplying kv_source_layer_idx is not allowed");
    Gemma4Config c;
    c.raw_config = root;
    Json t = root.value("text_config", Json::object());
    if (t.is_null()) t = Json::object();
    if (!t.is_object()) fail("text_config must be an object");
    defaults(t, {{"model_type","gemma4_text"},{"hidden_size",2304},{"vocab_size",262144},
        {"num_hidden_layers",30},{"intermediate_size",9216},{"num_attention_heads",8},
        {"num_key_value_heads",4},{"head_dim",256},{"global_head_dim",512},
        {"num_global_key_value_heads",nullptr},{"num_kv_shared_layers",0},
        {"hidden_size_per_layer_input",256},{"vocab_size_per_layer_input",262144},
        {"hidden_activation","gelu_pytorch_tanh"},{"rms_norm_eps",1e-6},
        {"max_position_embeddings",131072},{"attention_k_eq_v",false},
        {"enable_moe_block",false},{"use_double_wide_mlp",false},
        {"num_experts",nullptr},{"top_k_experts",nullptr},{"moe_intermediate_size",nullptr},
        {"attention_bias",false},{"tie_word_embeddings",true},{"sliding_window",512},
        {"pad_token_id",0},{"bos_token_id",2},{"eos_token_id",1},
        {"final_logit_softcapping",nullptr},{"use_bidirectional_attention",nullptr}});
    if (t.at("model_type") != "gemma4_text") fail("text_config.model_type must be gemma4_text");
    if (t.contains("kv_source_layer_idx")) fail("kv_source_layer_idx must be derived from same-type producers");
    c.hidden_size = integer(t,"hidden_size"); c.vocab_size = integer(t,"vocab_size");
    c.num_hidden_layers = integer(t,"num_hidden_layers"); c.intermediate_size = integer(t,"intermediate_size");
    c.num_attention_heads = integer(t,"num_attention_heads"); c.num_key_value_heads = integer(t,"num_key_value_heads");
    c.head_dim = integer(t,"head_dim"); c.global_head_dim = integer(t,"global_head_dim");
    if (!t.at("num_global_key_value_heads").is_null()) c.num_global_key_value_heads = integer(t,"num_global_key_value_heads");
    c.num_kv_shared_layers = integer(t,"num_kv_shared_layers",0);
    if (c.num_kv_shared_layers >= c.num_hidden_layers) fail("Shared-KV requires an earlier same-type producer; invalid kv_source_layer_idx");
    c.hidden_size_per_layer_input = integer(t,"hidden_size_per_layer_input",0);
    c.vocab_size_per_layer_input = integer(t,"vocab_size_per_layer_input");
    c.max_position_embeddings = integer(t,"max_position_embeddings");
    c.attention_k_eq_v = t.at("attention_k_eq_v").get<bool>();
    c.enable_moe_block = t.at("enable_moe_block").get<bool>();
    c.use_double_wide_mlp = t.at("use_double_wide_mlp").get<bool>();
    c.attention_bias = t.at("attention_bias").get<bool>();
    c.tie_word_embeddings = root.value("tie_word_embeddings", true);
    c.hidden_activation = t.at("hidden_activation").get<std::string>();
    if (c.hidden_activation.empty()) fail("hidden_activation must be nonempty");
    c.rms_norm_eps = positive(t,"rms_norm_eps");
    c.num_experts = optional_count(t,"num_experts"); c.top_k_experts = optional_count(t,"top_k_experts");
    c.moe_intermediate_size = optional_count(t,"moe_intermediate_size");
    if (!t.at("final_logit_softcapping").is_null()) c.final_logit_softcapping = positive(t,"final_logit_softcapping");
    if (!t.at("use_bidirectional_attention").is_null()) {
        c.use_bidirectional_attention = t.at("use_bidirectional_attention").get<std::string>();
        if (*c.use_bidirectional_attention != "all" && *c.use_bidirectional_attention != "vision") fail("invalid use_bidirectional_attention");
        if (*c.use_bidirectional_attention == "all") t["sliding_window"] = integer(t,"sliding_window") / 2 + 1;
    }
    integer(t,"sliding_window");
    if (!t.contains("layer_types") || t.at("layer_types").is_null()) {
        t["layer_types"] = Json::array();
        for (int i=0;i<c.num_hidden_layers;++i) t["layer_types"].push_back((i+1)%6 ? "sliding_attention" : "full_attention");
    }
    if (!t.at("layer_types").is_array() || t.at("layer_types").size() != static_cast<size_t>(c.num_hidden_layers)) fail("layer_types length must equal num_hidden_layers");
    for (const auto &v : t.at("layer_types")) if (v != "sliding_attention" && v != "full_attention") fail("unknown layer_types entry");
    // Match the official post-init correction, including nonstandard patterns.
    t["layer_types"].back() = "full_attention";
    if (!t.contains("rope_parameters") || t.at("rope_parameters").is_null())
        t["rope_parameters"] = {{"sliding_attention",{{"rope_type","default"},{"rope_theta",10000.0}}},
            {"full_attention",{{"rope_type","proportional"},{"rope_theta",1000000.0},{"partial_rotary_factor",0.25}}}};
    if (!t.at("rope_parameters").is_object()) fail("rope_parameters must be an object");
    const int first_shared = c.num_hidden_layers - c.num_kv_shared_layers;
    std::map<std::string,int> anchors;
    for (int i=0;i<first_shared;++i) anchors[t["layer_types"][i].get<std::string>()] = i;
    Json overrides = Json::object();
    const bool explicit_overrides = t.contains("per_layer_config");
    if (explicit_overrides) {
        overrides = t.at("per_layer_config");
        if (!overrides.is_object()) fail("per_layer_config must be an object indexed by layer");
        const std::set<std::string> allowed{"head_dim","num_attention_heads","num_key_value_heads","intermediate_size",
            "hidden_size_per_layer_input","hidden_activation","rms_norm_eps","rope_parameters"};
        for (auto it=overrides.begin();it!=overrides.end();++it) {
            size_t used=0; int index=std::stoi(it.key(),&used);
            if (used!=it.key().size() || index<0 || index>=c.num_hidden_layers || !it.value().is_object()) fail("invalid per_layer_config index or value");
            for (auto f=it.value().begin();f!=it.value().end();++f)
                if (!allowed.count(f.key())) fail("unsupported per_layer_config field: "+f.key()+" (KV sources are derived)");
        }
    }
    for (int i=0;i<c.num_hidden_layers;++i) {
        LayerSpec s;
        s.layer_idx=i; s.layer_type=t["layer_types"][i].get<std::string>();
        s.is_sliding=s.layer_type=="sliding_attention";
        Json layer=t;
        if (!explicit_overrides && !s.is_sliding) {
            layer["head_dim"]=c.global_head_dim;
            if (c.attention_k_eq_v && c.num_global_key_value_heads) layer["num_key_value_heads"]=*c.num_global_key_value_heads;
        }
        if (explicit_overrides && overrides.contains(std::to_string(i))) layer.update(overrides.at(std::to_string(i)));
        if (s.is_sliding) s.sliding_window=integer(t,"sliding_window");
        s.num_q_heads=integer(layer,"num_attention_heads"); s.num_kv_heads=integer(layer,"num_key_value_heads"); s.head_dim=integer(layer,"head_dim");
        if (s.num_q_heads%s.num_kv_heads || s.head_dim%2) fail("attention requires divisible Q/KV head counts and even head_dim");
        s.attention_k_eq_v=c.attention_k_eq_v && !s.is_sliding;
        s.owns_kv=i<first_shared; s.has_k_proj=s.owns_kv; s.has_v_proj=s.owns_kv && !s.attention_k_eq_v;
        if (!anchors.count(s.layer_type)) fail("Shared-KV missing same-type producer; invalid kv_source_layer_idx");
        s.kv_source_layer_idx=s.owns_kv ? i : anchors.at(s.layer_type);
        s.kv_sharing_mode=!s.owns_kv ? "reuse" : (anchors.at(s.layer_type)==i ? "store" : "none");
        s.ffn_intermediate_size=integer(layer,"intermediate_size");
        if (c.use_double_wide_mlp && !s.owns_kv) {
            if (s.ffn_intermediate_size>std::numeric_limits<int>::max()/2) fail("double-width MLP overflow");
            s.ffn_intermediate_size*=2;
        }
        s.ple_dim=integer(layer,"hidden_size_per_layer_input",0); s.has_ple=s.ple_dim!=0;
        s.has_moe=c.enable_moe_block;
        s.num_experts=s.has_moe ? c.num_experts : 0;
        s.top_k_experts=s.has_moe ? c.top_k_experts : 0;
        s.moe_intermediate_size=s.has_moe ? c.moe_intermediate_size : 0;
        if (s.has_moe && (!s.num_experts || !s.top_k_experts || !s.moe_intermediate_size || s.top_k_experts>s.num_experts)) fail("invalid MoE expert dimensions or top_k_experts");
        s.hidden_activation=layer.at("hidden_activation").get<std::string>(); s.rms_norm_eps=positive(layer,"rms_norm_eps");
        const auto &ropes=layer.at("rope_parameters");
        if (!ropes.contains(s.layer_type) || !ropes.at(s.layer_type).is_object()) fail("missing per-type rope_parameters");
        s.rope_parameters=ropes.at(s.layer_type);
        defaults(s.rope_parameters,{{"rope_type","default"},{"factor",1.0},{"partial_rotary_factor",1.0}});
        s.rope_type=s.rope_parameters.at("rope_type").get<std::string>();
        s.rope_theta=positive(s.rope_parameters,"rope_theta"); s.rope_factor=positive(s.rope_parameters,"factor");
        if (!s.rope_parameters.at("partial_rotary_factor").is_number()) fail("partial_rotary_factor must be numeric");
        s.partial_rotary_factor=s.rope_parameters.at("partial_rotary_factor").get<double>();
        if (!std::isfinite(s.partial_rotary_factor) || s.partial_rotary_factor<0 || s.partial_rotary_factor>1)
            fail("partial_rotary_factor must be in [0, 1]");
        s.rotary_half_pairs=static_cast<int>(std::floor(s.partial_rotary_factor*s.head_dim/2));
        s.rotary_second_start=s.head_dim/2;
        c.layer_specs.push_back(s);
    }
    for (const auto &s:c.layer_specs) if (!s.owns_kv) {
        const auto &source=c.layer_specs.at(s.kv_source_layer_idx);
        if (s.kv_source_layer_idx>=s.layer_idx || source.layer_type!=s.layer_type || !source.owns_kv
            || source.num_kv_heads!=s.num_kv_heads || source.head_dim!=s.head_dim) fail("invalid kv_source_layer_idx or producer geometry");
    }
    c.text_config=t;
    c.vision_config=tower(root,"vision_config",{{"model_type","gemma4_vision"},{"hidden_size",768},
        {"intermediate_size",3072},{"num_hidden_layers",16},{"num_attention_heads",12},{"num_key_value_heads",12},
        {"head_dim",64},{"hidden_activation","gelu_pytorch_tanh"},{"rms_norm_eps",1e-6},
        {"patch_size",16},{"pooling_kernel_size",3},{"position_embedding_size",10240},
        {"use_clipped_linears",false},{"standardize",false},{"max_position_embeddings",131072}});
    c.audio_config=tower(root,"audio_config",{{"model_type","gemma4_audio"},{"hidden_size",1024},
        {"num_hidden_layers",12},{"num_attention_heads",8},{"hidden_act","silu"},{"rms_norm_eps",1e-6},
        {"subsampling_conv_channels",{128,32}},{"conv_kernel_size",5},{"residual_weight",0.5},
        {"attention_chunk_size",12},{"attention_context_left",13},{"attention_context_right",0},
        {"attention_logit_cap",50.0},{"attention_invalid_logits_value",-1e9},{"use_clipped_linears",true},
        {"gradient_clipping",1e10},{"output_proj_dims",1536}});
    c.has_vision_tower=!c.vision_config.is_null(); if(c.has_vision_tower) c.vision=VisionConfig::from_json(c.vision_config); c.has_audio_tower=!c.audio_config.is_null(); if(c.has_audio_tower) c.audio=AudioConfig::from_json(c.audio_config);
    c.special_token_ids={{"pad_token_id",nullptr},{"bos_token_id",nullptr},{"eos_token_id",nullptr},
        {"boi_token_id",255999},{"eoi_token_id",258882},{"image_token_id",258880},{"video_token_id",258884},
        {"boa_token_id",256000},{"eoa_token_index",258883},{"eoa_token_id",nullptr},{"audio_token_id",258881}};
    for (auto it=c.special_token_ids.begin();it!=c.special_token_ids.end();++it) {
        if (root.contains(it.key())) it.value()=root.at(it.key());
        token(it.value(),it.key());
    }
    c.effective_token_ids=c.special_token_ids;
    for (const auto *key:{"pad_token_id","bos_token_id","eos_token_id"}) {
        token(t.at(key),key); c.text_token_ids[key]=t.at(key);
        if (c.effective_token_ids[key].is_null()) c.effective_token_ids[key]=t.at(key);
    }
    if (c.effective_token_ids["eoa_token_id"].is_null()) c.effective_token_ids["eoa_token_id"]=c.special_token_ids["eoa_token_index"];
    return c;
}
} // namespace

AudioConfig AudioConfig::from_json(const nlohmann::json &j) {
    AudioConfig a;
    a.hidden_size=j.value("hidden_size",a.hidden_size);
    a.num_hidden_layers=j.value("num_hidden_layers",a.num_hidden_layers);
    a.num_attention_heads=j.value("num_attention_heads",a.num_attention_heads);
    a.conv_kernel_size=j.value("conv_kernel_size",a.conv_kernel_size);
    a.attention_chunk_size=j.value("attention_chunk_size",a.attention_chunk_size);
    a.attention_context_left=j.value("attention_context_left",a.attention_context_left);
    a.attention_context_right=j.value("attention_context_right",a.attention_context_right);
    a.output_proj_dims=j.value("output_proj_dims",a.output_proj_dims);
    a.subsampling_conv_channels=j.value("subsampling_conv_channels",a.subsampling_conv_channels);
    a.residual_weight=j.value("residual_weight",a.residual_weight);
    a.attention_logit_cap=j.value("attention_logit_cap",a.attention_logit_cap);
    a.attention_invalid_logits_value=j.value("attention_invalid_logits_value",a.attention_invalid_logits_value);
    a.rms_norm_eps=j.value("rms_norm_eps",a.rms_norm_eps);
    a.gradient_clipping=j.value("gradient_clipping",a.gradient_clipping);
    a.initializer_range=j.value("initializer_range",a.initializer_range);
    a.use_clipped_linears=j.value("use_clipped_linears",a.use_clipped_linears);
    a.hidden_act=j.value("hidden_act",a.hidden_act);
    if(a.hidden_size<1||a.num_hidden_layers<1||a.num_attention_heads<1||a.hidden_size%a.num_attention_heads||
       a.conv_kernel_size<1||a.attention_chunk_size<1||a.attention_context_left<2||a.attention_context_right!=0||a.attention_chunk_size+a.attention_context_left-1>256||
       a.subsampling_conv_channels.size()!=2||a.subsampling_conv_channels[0]!=128||a.subsampling_conv_channels[1]<2||a.subsampling_conv_channels[1]>128||(a.subsampling_conv_channels[1]&(a.subsampling_conv_channels[1]-1))||
       a.hidden_size%2||a.output_proj_dims<1||!std::isfinite(a.gradient_clipping)||a.gradient_clipping<=0||!std::isfinite(a.residual_weight)||a.hidden_act!="silu"||!std::isfinite(a.rms_norm_eps)||a.rms_norm_eps<=0||
       !std::isfinite(a.attention_logit_cap)||a.attention_logit_cap<=0||a.attention_invalid_logits_value>=0)
        throw std::runtime_error("[Gemma4Audio] unsupported/invalid audio configuration");
    return a;
}
nlohmann::json AudioConfig::to_json() const {
    nlohmann::json j;
    j["hidden_size"]=hidden_size;
    j["num_hidden_layers"]=num_hidden_layers;
    j["num_attention_heads"]=num_attention_heads;
    j["conv_kernel_size"]=conv_kernel_size;
    j["attention_chunk_size"]=attention_chunk_size;
    j["attention_context_left"]=attention_context_left;
    j["attention_context_right"]=attention_context_right;
    j["output_proj_dims"]=output_proj_dims;
    j["subsampling_conv_channels"]=subsampling_conv_channels;
    j["residual_weight"]=residual_weight;
    j["attention_logit_cap"]=attention_logit_cap;
    j["attention_invalid_logits_value"]=attention_invalid_logits_value;
    j["rms_norm_eps"]=rms_norm_eps;
    j["gradient_clipping"]=gradient_clipping;
    j["initializer_range"]=initializer_range;
    j["use_clipped_linears"]=use_clipped_linears;
    j["hidden_act"]=hidden_act;
    return j;
}
VisionConfig VisionConfig::from_json(const nlohmann::json &j) {
    VisionConfig v;
    v.hidden_size=j.value("hidden_size",v.hidden_size);
    v.intermediate_size=j.value("intermediate_size",v.intermediate_size);
    v.num_hidden_layers=j.value("num_hidden_layers",v.num_hidden_layers);
    v.num_attention_heads=j.value("num_attention_heads",v.num_attention_heads);
    v.num_key_value_heads=j.value("num_key_value_heads",v.num_key_value_heads);
    v.head_dim=j.value("head_dim",v.head_dim);
    v.global_head_dim=j.value("global_head_dim",v.head_dim);
    v.patch_size=j.value("patch_size",v.patch_size);
    v.pooling_kernel_size=j.value("pooling_kernel_size",v.pooling_kernel_size);
    v.position_embedding_size=j.value("position_embedding_size",v.position_embedding_size);
    v.max_position_embeddings=j.value("max_position_embeddings",v.max_position_embeddings);
    v.default_output_length=j.value("default_output_length",v.default_output_length);
    v.use_clipped_linears=j.value("use_clipped_linears",v.use_clipped_linears);
    v.standardize=j.value("standardize",v.standardize);
    v.attention_bias=j.value("attention_bias",v.attention_bias);
    v.rms_norm_eps=j.value("rms_norm_eps",v.rms_norm_eps);
    v.attention_dropout=j.value("attention_dropout",v.attention_dropout);
    v.initializer_range=j.value("initializer_range",v.initializer_range);
    v.hidden_activation=j.value("hidden_activation",v.hidden_activation);
    auto rp=j.value("rope_parameters",nlohmann::json::object());
    if(!rp.is_null()) {v.rope_theta=rp.value("rope_theta",100.0); v.rope_type=rp.value("rope_type",std::string("axial"));}
    // HF normalizes the legacy default tag to its class default axial type.
    if(v.rope_type=="default") v.rope_type="axial";
    if(v.hidden_size<1||v.intermediate_size<1||v.num_hidden_layers<1||v.num_attention_heads<1||
       v.num_key_value_heads<1||v.num_attention_heads%v.num_key_value_heads||v.head_dim<4||v.head_dim%4||
       v.patch_size<1||v.pooling_kernel_size<1||v.position_embedding_size<1||
       !std::isfinite(v.rms_norm_eps)||v.rms_norm_eps<=0||!std::isfinite(v.rope_theta)||v.rope_theta<=0||
       v.rope_type!="axial"||v.hidden_activation!="gelu_pytorch_tanh"||v.attention_bias||v.attention_dropout!=0)
        throw std::runtime_error("unsupported/invalid vision configuration");
    return v;
}
nlohmann::json VisionConfig::to_json() const {
    nlohmann::json j;
    j["hidden_size"]=hidden_size;
    j["intermediate_size"]=intermediate_size;
    j["num_hidden_layers"]=num_hidden_layers;
    j["num_attention_heads"]=num_attention_heads;
    j["num_key_value_heads"]=num_key_value_heads;
    j["head_dim"]=head_dim;
    j["global_head_dim"]=global_head_dim;
    j["patch_size"]=patch_size;
    j["pooling_kernel_size"]=pooling_kernel_size;
    j["position_embedding_size"]=position_embedding_size;
    j["max_position_embeddings"]=max_position_embeddings;
    j["default_output_length"]=default_output_length;
    j["use_clipped_linears"]=use_clipped_linears;
    j["standardize"]=standardize;
    j["attention_bias"]=attention_bias;
    j["rms_norm_eps"]=rms_norm_eps;
    j["attention_dropout"]=attention_dropout;
    j["initializer_range"]=initializer_range;
    j["hidden_activation"]=hidden_activation;
    j["rope_parameters"]={{"rope_type",rope_type},{"rope_theta",rope_theta}};
    return j;
}
nlohmann::json LayerSpec::to_json() const {
    nlohmann::json j;
#define FIELD(name) j[#name]=name
    FIELD(layer_idx); FIELD(layer_type); FIELD(is_sliding);
    j["sliding_window"]=sliding_window ? nlohmann::json(*sliding_window) : nlohmann::json(nullptr);
    FIELD(num_q_heads); FIELD(num_kv_heads); FIELD(head_dim); FIELD(rope_theta); FIELD(partial_rotary_factor);
    FIELD(rope_type); FIELD(rope_factor); FIELD(rotary_half_pairs); FIELD(rotary_first_start); FIELD(rotary_second_start);
    FIELD(attn_scaling); FIELD(attention_k_eq_v); FIELD(owns_kv); FIELD(has_k_proj); FIELD(has_v_proj);
    FIELD(kv_source_layer_idx); FIELD(kv_sharing_mode); FIELD(ffn_intermediate_size);
    FIELD(has_ple); FIELD(ple_dim); FIELD(has_moe); FIELD(num_experts); FIELD(top_k_experts); FIELD(moe_intermediate_size);
    FIELD(hidden_activation); FIELD(rms_norm_eps); FIELD(rope_parameters);
#undef FIELD
    return j;
}
nlohmann::json Gemma4Config::to_json() const {
    nlohmann::json j;
#define FIELD(name) j[#name]=name
    j["model_type"]="gemma4";
    FIELD(hidden_size); FIELD(vocab_size); FIELD(num_hidden_layers); FIELD(intermediate_size); FIELD(max_position_embeddings);
    FIELD(num_attention_heads); FIELD(num_key_value_heads); FIELD(head_dim); FIELD(global_head_dim);
    j["num_global_key_value_heads"]=num_global_key_value_heads ? nlohmann::json(*num_global_key_value_heads) : nlohmann::json(nullptr);
    FIELD(num_kv_shared_layers); FIELD(hidden_size_per_layer_input); FIELD(vocab_size_per_layer_input);
    FIELD(attention_k_eq_v); FIELD(enable_moe_block); FIELD(use_double_wide_mlp);
    FIELD(num_experts); FIELD(top_k_experts); FIELD(moe_intermediate_size); FIELD(attention_bias);
    FIELD(tie_word_embeddings); FIELD(hidden_activation); FIELD(rms_norm_eps);
    j["final_logit_softcapping"]=final_logit_softcapping ? nlohmann::json(*final_logit_softcapping) : nlohmann::json(nullptr);
    j["use_bidirectional_attention"]=use_bidirectional_attention ? nlohmann::json(*use_bidirectional_attention) : nlohmann::json(nullptr);
    j["audio_spec"]=audio ? audio->to_json() : nlohmann::json(nullptr);
    j["vision_spec"]=vision ? vision->to_json() : nlohmann::json(nullptr);
    FIELD(has_vision_tower); FIELD(has_audio_tower); FIELD(text_config); FIELD(vision_config); FIELD(audio_config);
    FIELD(special_token_ids); FIELD(text_token_ids); FIELD(effective_token_ids); FIELD(raw_config);
#undef FIELD
    j["layer_specs"]=nlohmann::json::array();
    for (const auto &s:layer_specs) j["layer_specs"].push_back(s.to_json());
    return j;
}
Gemma4Config Gemma4Config::from_json_string(const std::string &text) {
    try { return parse(nlohmann::json::parse(text)); }
    catch (const std::exception &e) { throw std::runtime_error(std::string("[Gemma4Config] parse failed: ")+e.what()); }
}
Gemma4Config Gemma4Config::from_json(const std::string &path) {
    std::ifstream file(path);
    if (!file) fail("cannot open config file: "+path);
    std::ostringstream buffer; buffer<<file.rdbuf();
    if (file.bad()) fail("cannot read config file: "+path);
    return from_json_string(buffer.str());
}
} // namespace gemma4
