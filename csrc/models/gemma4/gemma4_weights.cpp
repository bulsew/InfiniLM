#ifdef GEMMA4_WITH_METAX
#include "gemma4_weights.hpp"
#include <limits>
namespace gemma4 {
void runtime_check(gemma4Error_t e, const char *where) {
    if (e) {
        throw std::runtime_error(std::string("[Gemma4 Runtime] ") + where + ": " + gemma4GetErrorString(e));
    }
}
std::shared_ptr<MemoryPool> make_memory_pool() {
    int device=0;
    runtime_check(gemma4GetDevice(&device), "pool device");
    return std::make_shared<MemoryPool>([device](size_t n) {
        runtime_check(mcSetDevice(device), "pool allocation device");
        void *p=nullptr;
        auto e=gemma4Malloc(&p,n);
        if(e) {throw std::runtime_error(std::string("[Gemma4Memory] driver allocate bytes=")+std::to_string(n)+": "+gemma4GetErrorString(e));}
        return p;
    }, [device](void *p) {
        runtime_check(mcSetDevice(device), "pool free device");
        runtime_check(gemma4Free(p), "pool driver free");
    });
}
nlohmann::json pool_stats_json(const MemoryPool::Stats &s) {
    return {{"in_use_blocks",s.in_use_blocks},{"in_use_bytes",s.in_use_bytes},
      {"cached_free_blocks",s.cached_free_blocks},{"cached_free_bytes",s.cached_free_bytes},
      {"peak_in_use_bytes",s.peak_in_use_bytes},{"driver_alloc_count",s.driver_alloc_count},
      {"driver_free_count",s.driver_free_count},{"trim_count",s.trim_count},
      {"last_trim_freed_bytes",s.last_trim_freed_bytes},{"last_trim_ms",s.last_trim_ms}};
}
DeviceBuffer::DeviceBuffer(size_t n, std::shared_ptr<MemoryPool> allocator) : bytes(n), pool(std::move(allocator)) {
    if (n) {
        if(pool) {data=pool->allocate(n);} else {runtime_check(gemma4Malloc(&data, n), "allocate");}
    }
}
DeviceBuffer::~DeviceBuffer() {
    if (data) {
        if(pool) {pool->deallocate(data);} else {gemma4Free(data);}
    }
}
Gemma4Weights::Gemma4Weights(const Gemma4Config &c, bool vision_only, bool audio_only) {
    if(audio_only) {
        if(!c.audio) throw std::invalid_argument("[Gemma4Audio] model has no audio tower");
        const auto &a=*c.audio;int H=a.hidden_size,F=4*H,D=H/a.num_attention_heads;
        auto add=[&](const std::string &n,std::vector<int64_t> shape){expected["model.audio_tower."+n]=shape;};
        auto linear=[&](const std::string &n,int O,int I){add(n+".linear.weight",{O,I});
            if(a.use_clipped_linears)for(auto bound:{"input_min","input_max","output_min","output_max"})add(n+"."+bound,{1});};
        int in=1;
        for(int i=0;i<2;++i){int out=a.subsampling_conv_channels[i];auto n="subsample_conv_projection.layer"+std::to_string(i)+".";
            add(n+"conv.weight",{out,in,3,3});add(n+"norm.weight",{out});in=out;}
        add("subsample_conv_projection.input_proj_linear.weight",{H,32*in});
        for(int i=0;i<a.num_hidden_layers;++i){auto n="layers."+std::to_string(i)+".";
            for(auto f:{"feed_forward1.","feed_forward2."}){linear(n+f+"ffw_layer_1",F,H);linear(n+f+"ffw_layer_2",H,F);
                add(n+f+"pre_layer_norm.weight",{H});add(n+f+"post_layer_norm.weight",{H});}
            for(auto f:{"q_proj","k_proj","v_proj","post"})linear(n+"self_attn."+f,H,H);
            add(n+"self_attn.relative_k_proj.weight",{H,H});add(n+"self_attn.per_dim_scale",{D});
            linear(n+"lconv1d.linear_start",2*H,H);linear(n+"lconv1d.linear_end",H,H);
            add(n+"lconv1d.depthwise_conv1d.weight",{H,1,a.conv_kernel_size});
            for(auto norm:{"norm_pre_attn","norm_post_attn","norm_out","lconv1d.pre_layer_norm","lconv1d.conv_norm"})add(n+norm+".weight",{H});
        }
        add("output_proj.weight",{a.output_proj_dims,H});add("output_proj.bias",{a.output_proj_dims});
        expected["model.embed_audio.embedding_projection.weight"]={c.hidden_size,a.output_proj_dims};
        return;
    }
    if(vision_only) {
        if(!c.vision) throw std::runtime_error("vision configuration is absent");
        const auto &v=*c.vision;
        int H=v.hidden_size, D=v.head_dim, Q=v.num_attention_heads, K=v.num_key_value_heads, F=v.intermediate_size;
        auto add=[&](const std::string &n,std::vector<int64_t> shape){expected["model.vision_tower."+n]=shape;};
        auto linear=[&](const std::string &n,int out,int in){
            add(n+".linear.weight",{out,in});
            if(v.use_clipped_linears) for(auto bound:{"input_min","input_max","output_min","output_max"}) add(n+"."+bound,{1});
        };
        add("patch_embedder.input_proj.weight",{H,3*v.patch_size*v.patch_size});
        add("patch_embedder.position_embedding_table",{2,v.position_embedding_size,H});
        for(int i=0;i<v.num_hidden_layers;++i) {
            auto n="encoder.layers."+std::to_string(i)+".";
            for(auto norm:{"input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm"}) add(n+norm+".weight",{H});
            add(n+"self_attn.q_norm.weight",{D});add(n+"self_attn.k_norm.weight",{D});
            linear(n+"self_attn.q_proj",Q*D,H);linear(n+"self_attn.k_proj",K*D,H);
            linear(n+"self_attn.v_proj",K*D,H);linear(n+"self_attn.o_proj",H,Q*D);
            linear(n+"mlp.gate_proj",F,H);linear(n+"mlp.up_proj",F,H);linear(n+"mlp.down_proj",H,F);
        }
        if(v.standardize) {add("std_bias",{H});add("std_scale",{H});}
        expected["model.embed_vision.embedding_projection.weight"]={c.hidden_size,H};
        return;
    }
    auto add = [&](std::string n, std::vector<int64_t> s) { expected["model.language_model." + n] = s; };
    int H = c.hidden_size, L = c.num_hidden_layers, P = c.hidden_size_per_layer_input;
    add("embed_tokens.weight", {c.vocab_size, H});
    add("norm.weight", {H});
    if (P) {
        add("embed_tokens_per_layer.weight", {c.vocab_size_per_layer_input, int64_t(L) * P});
        add("per_layer_model_projection.weight", {int64_t(L) * P, H});
        add("per_layer_projection_norm.weight", {P});
    }
    if (!c.tie_word_embeddings) {
        expected["lm_head.weight"] = {c.vocab_size, H};
    }
    for (auto &s : c.layer_specs) {
        std::string pre = "layers." + std::to_string(s.layer_idx) + ".";
        int D = s.head_dim, Q = s.num_q_heads, K = s.num_kv_heads, F = s.ffn_intermediate_size;
        add(pre + "self_attn.q_proj.weight", {Q * D, H});
        add(pre + "self_attn.o_proj.weight", {H, Q * D});
        add(pre + "self_attn.q_norm.weight", {D});
        if (s.owns_kv) {
            add(pre + "self_attn.k_proj.weight", {K * D, H});
            add(pre + "self_attn.k_norm.weight", {D});
            if (s.has_v_proj) {
                add(pre + "self_attn.v_proj.weight", {K * D, H});
            }
        }
        for (auto n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
            add(pre + n + ".weight", {H});
        }
        add(pre + "mlp.gate_proj.weight", {F, H});
        add(pre + "mlp.up_proj.weight", {F, H});
        add(pre + "mlp.down_proj.weight", {H, F});
        add(pre + "layer_scalar", {1});
        if (s.has_ple) {
            add(pre + "per_layer_input_gate.weight", {P, H});
            add(pre + "per_layer_projection.weight", {H, P});
            add(pre + "post_per_layer_input_norm.weight", {H});
        }
    }
}
void Gemma4Weights::allocate_weight_on_device(const std::string &n, const std::vector<int64_t> &shape) {
    if (!expected.count(n) || expected.at(n) != shape || entries.count(n)) {
        throw std::runtime_error("unexpected/duplicate weight or shape: " + n);
    }
    size_t count = 1;
    for (auto d : shape) {
        if (d <= 0 || size_t(d) > std::numeric_limits<size_t>::max() / count / 2) {
            throw std::runtime_error("weight size overflow");
        }
        count *= d;
    }
    entries[n] = {std::make_shared<DeviceBuffer>(count * 2), shape, 0};
}
void Gemma4Weights::copy_weight_slice_h2d(const std::string &n, uintptr_t ptr, size_t offset, size_t bytes) {
    auto &e = entries.at(n);
    if (!ptr || offset != e.copied || offset > e.storage->bytes || bytes > e.storage->bytes - offset) {
        throw std::runtime_error("invalid weight slice: " + n);
    }
    runtime_check(gemma4MemcpyAsync(static_cast<char *>(e.storage->data) + offset, reinterpret_cast<void *>(ptr), bytes, gemma4MemcpyHostToDevice, nullptr), "weight H2D");
    runtime_check(gemma4StreamSynchronize(nullptr), "retain source until H2D completes");
    e.copied += bytes;
}
gemma4_bf16 *Gemma4Weights::get(const std::string &n) const {
    const auto &e = entries.at(n);
    if (e.copied != e.storage->bytes) {
        throw std::runtime_error("incomplete weight: " + n);
    }
    return e.storage->bf();
}
void Gemma4Weights::assert_all_resident_on_metax0() const {
    if (entries.size() != expected.size()) {
        throw std::runtime_error("missing expected weights");
    }
    for (auto &[n, e] : entries) {
        if (e.copied != e.storage->bytes) {
            throw std::runtime_error("incomplete weight " + n);
        }
        mcPointerAttribute_t p{};
        runtime_check(mcPointerGetAttributes(&p, e.storage->data), "weight pointer audit");
        if (p.device != 0 || p.memoryType != mcMemoryTypeDevice) {
            throw std::runtime_error("weight is not resident on device 0: " + n);
        }
    }
}
nlohmann::json Gemma4Weights::audit() const {
    assert_all_resident_on_metax0();
    size_t bytes = 0;
    for (auto &[n, e] : entries) {
        bytes += e.storage->bytes;
    }
    return {{"cpu_tensors", 0}, {"metax0_tensors", entries.size()}, {"device_bytes", bytes}};
}
} // namespace gemma4

#endif
