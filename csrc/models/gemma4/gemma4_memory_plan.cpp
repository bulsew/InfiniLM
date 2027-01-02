#include "gemma4_memory_plan.hpp"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
namespace gemma4 {
namespace {
size_t product(std::initializer_list<size_t> values) {
    size_t result = 1;
    for (auto v : values) {
        if (v && result > std::numeric_limits<size_t>::max()/v) { throw std::runtime_error("[Gemma4Memory] memory plan overflow"); }
        result *= v;
    }
    return result;
}
}
size_t MemoryPlan::total_bytes() const { return kv_bytes+rope_bytes+attention_bytes+transient_bytes+activation_bytes+safety_bytes; }
nlohmann::json MemoryPlan::json() const {
    return {{"kv_bytes",kv_bytes},{"rope_bytes",rope_bytes},{"attention_bytes",attention_bytes},
            {"prefill_transient_bytes",transient_bytes},{"activation_bytes",activation_bytes},
            {"safety_bytes",safety_bytes},{"required_bytes",total_bytes()},{"work_bytes",work_bytes}};
}
MemoryPlan make_memory_plan(const Gemma4Config &c, int cap, bool reference) {
    if (cap <= 0 || cap > c.max_position_embeddings) { throw std::runtime_error("[Gemma4Memory] invalid cache capacity"); }
    MemoryPlan p;
    size_t T=cap,H=c.hidden_size,L=c.num_hidden_layers,P=c.hidden_size_per_layer_input;
    size_t qd=0,kd=0,F=0,Q=0,decode_arena=0;
    std::map<std::string,size_t> types;
    for (auto &s:c.layer_specs) {
        qd=std::max(qd,size_t(s.num_q_heads)*s.head_dim);
        kd=std::max(kd,size_t(s.num_kv_heads)*s.head_dim);
        F=std::max(F,size_t(s.ffn_intermediate_size));
        Q=std::max(Q,size_t(s.num_q_heads));
        types[s.layer_type]=s.head_dim;
        if (s.is_sliding && !reference && T > size_t(*s.sliding_window)) {
            size_t n=*s.sliding_window;
            size_t prefix=(product({4,size_t(s.num_q_heads),n})+255)&~size_t(255);
            size_t one_kv=(product({2,n,size_t(s.num_kv_heads),size_t(s.head_dim)})+255)&~size_t(255);
            decode_arena=std::max(decode_arena,prefix+2*one_kv+4*n);
        }
        if (!s.owns_kv) { continue; }
        size_t slots=s.is_sliding&&!reference?size_t(*s.sliding_window):T;
        p.kv_bytes+=product({4,slots,size_t(s.num_kv_heads),size_t(s.head_dim)});
        if(s.is_sliding) {
            p.kv_bytes+=product({4,size_t(*s.sliding_window)});
            if(!reference&&T>size_t(*s.sliding_window)) {
                p.transient_bytes+=product({4,T,size_t(s.num_kv_heads),size_t(s.head_dim)});
            }
        }
    }
    for(auto &t:types) { p.rope_bytes+=product({4,T,t.second}); }
    p.attention_bytes=std::max(product({4,Q,std::min<size_t>(512,T),T}),decode_arena);
    for(auto n:{"hidden","norm","attn_projected","ff","final_norm"}) {p.work_bytes[n]=product({2,T,H});}
    for(auto n:{"q","qn","qr","joined"}) {p.work_bytes[n]=product({2,T,qd});}
    for(auto n:{"k","kn","kr","v","vn"}) {p.work_bytes[n]=product({2,T,kd});}
    for(auto n:{"gate","up","act"}) {p.work_bytes[n]=product({2,T,F});}
    p.work_bytes["logits"]=product({2,size_t(c.vocab_size)});
    p.work_bytes["input_ids"]=product({8,T});
    p.work_bytes["next_token"]=8;
    if(P) {
        for(auto n:{"ple_identity","ple_project","ple_context","ple_combined"}) {p.work_bytes[n]=product({2,T,L,P});}
        for(auto n:{"plegate","pleslice","pleones"}) {p.work_bytes[n]=product({2,T,P});}
    }
    for(auto &w:p.work_bytes) {p.activation_bytes+=w.second;}
    return p;
}
} // namespace gemma4
