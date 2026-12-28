"""Numerical assertions against installed official Gemma4 classes, on CPU."""
import argparse
import inspect
import json
import os
from pathlib import Path


def verify(model_path=None):
    import torch
    from torch import nn
    import transformers.models.gemma4.modeling_gemma4 as m
    import transformers.models.gemma4.processing_gemma4 as processing
    from transformers import Gemma4Config, Gemma4TextConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    torch.manual_seed(20260404)
    torch.set_num_threads(1)
    report = {'modeling_path': inspect.getfile(m), 'processing_path': inspect.getfile(processing), 'checks': {}}

    def loc(obj):
        obj = inspect.unwrap(obj)
        lines, start = inspect.getsourcelines(obj)
        return {'path': inspect.getfile(obj), 'first_line': start, 'last_line': start + len(lines) - 1}

    def norm(x, w=None, eps=1e-6):
        y = x.float() * torch.pow(x.float().pow(2).mean(-1, keepdim=True) + eps, -0.5)
        if w is not None:
            y = y * w.float()
        return y.to(x.dtype)

    def close(a, b, tol=1e-6):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)

    def config(**kw):
        values = dict(vocab_size=32, hidden_size=8, intermediate_size=12,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=4, global_head_dim=8, hidden_size_per_layer_input=4,
                      vocab_size_per_layer_input=32, layer_types=['sliding_attention', 'full_attention'],
                      max_position_embeddings=64, sliding_window=8, final_logit_softcapping=3.0)
        values.update(kw)
        c = Gemma4TextConfig(**values)
        c._attn_implementation = 'eager'
        return c

    with torch.inference_mode():
        x = torch.tensor([[0.0, 0.125, -2.0, 3.25], [4.0, -0.2, 0.0, -7.0]])
        for dtype in [torch.float32, torch.bfloat16]:
            for scale in [False, True]:
                module = m.Gemma4RMSNorm(4, eps=0.01, with_scale=scale).to(dtype)
                if scale:
                    module.weight.copy_(torch.tensor([0.25, 0.5, 2.0, -1.0], dtype=dtype))
                value = x.to(dtype)
                actual = module(value)
                expected = norm(value, module.weight if scale else None, 0.01)
                assert torch.equal(actual, expected)
                if scale:
                    assert not torch.equal(actual, norm(value, 1.0 + module.weight, 0.01))
        report['checks']['rms_norm'] = dict(status='PASS', formula='cast_input(FP32(x)*(mean(FP32(x)^2)+eps)^(-0.5)*FP32(weight)); omit weight without scale', source=loc(m.Gemma4RMSNorm))

        c = config()
        real_path = model_path or os.environ.get('GEMMA4_E2B_DIR')
        real = json.loads((Path(real_path)/'config.json').read_text()) if real_path else None
        rope_config = Gemma4TextConfig(**real.get('text_config', real)) if real else c
        rope = m.Gemma4TextRotaryEmbedding(rope_config)
        details = []
        for typ in sorted(set(rope_config.layer_types)):
            lc = rope_config.per_layer_config[typ]
            d = lc.head_dim
            rp = rope_config.rope_parameters[typ]
            fraction = rp.get('partial_rotary_factor', 1.0)
            nrot = int(fraction * d // 2)
            inv = torch.cat((rp['rope_theta'] ** (-torch.arange(0, 2*nrot, 2).float()/d), torch.zeros(d//2-nrot)))
            inv /= rp.get('factor', 1.0)
            close(getattr(rope, typ+'_inv_freq'), inv)
            pos = torch.arange(3).unsqueeze(0)
            q = torch.arange(1, 1+1*3*2*d).reshape(1, 3, 2, d).float()/7
            cos, sin = rope(q, pos, typ)
            angle = torch.cat((pos[..., None]*inv, pos[..., None]*inv), -1)
            close(cos, angle.cos()); close(sin, angle.sin())
            expected = q * cos.unsqueeze(2) + torch.cat((-q[..., d//2:], q[..., :d//2]), -1)*sin.unsqueeze(2)
            actual = m.apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2)
            close(actual, expected)
            assert torch.equal(actual[..., nrot:d//2], q[..., nrot:d//2])
            assert torch.equal(actual[..., d//2+nrot:], q[..., d//2+nrot:])
            details.append(dict(layer_type=typ, head_dim=d, theta=rp['rope_theta'], partial_rotary_factor=fraction,
                                rotated_ranges=[[0,nrot],[d//2,d//2+nrot]]))
        report['checks']['proportional_rope'] = dict(status='PASS', formula='inv_i=theta^(-2i/D)/factor for i<floor(partial*D/2), remaining inv=0; duplicate angles across two halves; rotate_half=(-second_half,first_half)', cases=details, source=loc(m.Gemma4TextRotaryEmbedding), proportional_source=loc(ROPE_INIT_FUNCTIONS['proportional']), apply_source=loc(m.apply_rotary_pos_emb))

        att = m.Gemma4TextAttention(config(attention_k_eq_v=True), 1).eval()
        att.k_norm.weight.fill_(2.0)
        values = torch.randn(1, 3, 8)
        d = att.head_dim
        pos = m.Gemma4TextRotaryEmbedding(c)(values, torch.arange(3).unsqueeze(0), 'full_attention')
        captured = {}
        original = m.eager_attention_forward
        def attention_spy(module, query, key, value, *args, **kwargs):
            captured.update(query=query.clone(), key=key.clone(), value=value.clone())
            return original(module, query, key, value, *args, **kwargs)
        m.eager_attention_forward = attention_spy
        try:
            att(values, pos, None, {})
        finally:
            m.eager_attention_forward = original
        raw = att.k_proj(values).view(1,3,1,d)
        assert att.v_proj is None and not att.v_norm.with_scale
        close(captured['value'], norm(raw).transpose(1,2))
        close(captured['key'], m.apply_rotary_pos_emb(norm(raw,att.k_norm.weight),*pos,unsqueeze_dim=2).transpose(1,2))
        assert not torch.allclose(captured['value'], norm(norm(raw,att.k_norm.weight)).transpose(1,2),rtol=0,atol=0)
        report['checks']['attention_k_eq_v'] = dict(status='PASS', formula='rawK=k_proj(x); V=RMSNorm_no_scale(rawK); K=RoPE(RMSNorm_weighted(rawK)); V is taken before K norm and RoPE',source=loc(m.Gemma4TextAttention.forward))

        model = m.Gemma4TextModel(c).eval()
        ids = torch.tensor([[2,5,7]])
        embeddings = model.embed_tokens(ids)
        identity = model.get_per_layer_inputs(ids, embeddings)
        expected_identity = nn.functional.embedding(ids, model.embed_tokens_per_layer.weight) * c.hidden_size_per_layer_input**0.5
        close(identity, expected_identity.reshape(1,3,2,4))
        projected = nn.functional.linear(embeddings,model.per_layer_model_projection.weight)*c.hidden_size**-0.5
        context = norm(projected.reshape(1,3,2,4),model.per_layer_projection_norm.weight)
        close(model.project_per_layer_inputs(embeddings, None),context)
        close(model.project_per_layer_inputs(embeddings, identity),(identity+context)*2**-0.5)
        model.to(torch.bfloat16)
        embeddings_bf16=model.embed_tokens(ids)
        expected_main=nn.functional.embedding(ids,model.embed_tokens.weight)*torch.tensor(c.hidden_size**.5,dtype=torch.bfloat16)
        assert torch.equal(embeddings_bf16,expected_main)
        identity_bf16=model.get_per_layer_inputs(ids,embeddings_bf16)
        context_bf16=norm((nn.functional.linear(embeddings_bf16,model.per_layer_model_projection.weight)*c.hidden_size**-.5).reshape(1,3,2,4),model.per_layer_projection_norm.weight)
        assert torch.equal(model.project_per_layer_inputs(embeddings_bf16,identity_bf16),(context_bf16+identity_bf16)*2**-.5)
        report['checks']['ple'] = dict(status='PASS', formula='I=reshape(E_layer[ids]*cast_weight_dtype(sqrt(P))); C=RMSNorm(reshape(W*x/sqrt(H))); PLE=(I+C)/sqrt(2), or C when I absent; main embedding scale sqrt(H) is also cast to weight dtype before multiplication', source=loc(m.Gemma4TextModel.get_per_layer_inputs), project_source=loc(m.Gemma4TextModel.project_per_layer_inputs), init_source=loc(m.Gemma4TextModel.__init__),embedding_source=loc(m.Gemma4TextScaledWordEmbedding))

        mc = config(enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=4, hidden_size_per_layer_input=0)
        layer = m.Gemma4TextDecoderLayer(mc,1).eval()
        for name,param in layer.named_parameters():
            param.copy_(torch.randn_like(param)*0.25 + (1 if name.endswith('norm.weight') else 0))
        layer.router.scale.copy_(torch.linspace(0.5,1.5,8))
        layer.router.per_expert_scale.copy_(torch.tensor([0.5,1.0,1.5,2.0]))
        z=torch.randn(6,8)
        probs,weights,indices=layer.router(z)
        scores=nn.functional.linear(norm(z)*layer.router.scale*8**-0.5,layer.router.proj.weight)
        expected_probs=scores.float().softmax(-1)
        ew,ei=expected_probs.topk(2,-1)
        ew=(ew/ew.sum(-1,keepdim=True))*layer.router.per_expert_scale[ei]
        close(probs,expected_probs); assert torch.equal(indices,ei);close(weights,ew)
        expert_input=layer.pre_feedforward_layernorm_2(z)
        expected_moe=torch.zeros_like(z)
        for token in range(len(z)):
            for slot in range(2):
                e=int(ei[token,slot]); gate,up=nn.functional.linear(expert_input[token],layer.experts.gate_up_proj[e]).chunk(2)
                expected_moe[token]+=nn.functional.linear(layer.experts.act_fn(gate)*up,layer.experts.down_proj[e])*ew[token,slot]
        close(layer.experts(expert_input,ei,ew),expected_moe)
        class ZeroAttention(nn.Module):
            def forward(self,hidden_states,**kwargs):return torch.zeros_like(hidden_states),None
        layer.self_attn=ZeroAttention()
        residual=z.view(1,6,8)
        dense=layer.post_feedforward_layernorm_1(layer.mlp(layer.pre_feedforward_layernorm(residual)))
        moe=layer.post_feedforward_layernorm_2(expected_moe.reshape_as(residual))
        expected=(residual+layer.post_feedforward_layernorm(dense+moe))*layer.layer_scalar
        actual=layer(residual)
        close(actual,expected,2e-5)
        report['checks']['moe'] = dict(status='PASS',formula='r=RMSNorm_no_scale(x)*scale/sqrt(H); p=softmax(Wr,FP32); topk(p); w=p_top/sum(p_top)*expert_scale[top]; MLP branch and MoE branch have separate postnorms, sum then shared postnorm then residual; router input is residual before dense pre-norm', router_source=loc(m.Gemma4TextRouter), experts_source=loc(m.Gemma4TextExperts), decoder_source=loc(m.Gemma4TextDecoderLayer.forward))

        for dtype in [torch.float32,torch.bfloat16]:
            causal=m.Gemma4ForCausalLM(config()).eval().to(dtype)
            before=[]
            handle=causal.lm_head.register_forward_hook(lambda mod,args,out:before.append(out.clone()))
            try: output=causal(input_ids=ids,use_cache=False).logits
            finally:handle.remove()
            expected=torch.tanh(before[0]/3.0)*3.0
            assert output.dtype==before[0].dtype==dtype
            assert torch.equal(output,expected)
            multi_config=Gemma4Config(text_config=config(),vision_config=None,audio_config=None,
                                     image_token_id=29,video_token_id=30,audio_token_id=31)
            multi_config._attn_implementation='eager'
            conditional=m.Gemma4ForConditionalGeneration(multi_config).eval().to(dtype)
            before=[]
            handle=conditional.lm_head.register_forward_hook(lambda mod,args,out:before.append(out.clone()))
            try:output=conditional(input_ids=ids,use_cache=False).logits
            finally:handle.remove()
            assert output.dtype==dtype and torch.equal(output,torch.tanh(before[0]/3.0)*3.0)
        report['checks']['final_logit_softcapping']=dict(status='PASS',formula='lm_head -> logits/cap -> tanh -> *cap -> loss/output; dtype is lm_head output dtype (BF16 stays BF16), no explicit FP32 upcast',source=loc(m.Gemma4ForConditionalGeneration.forward),causal_source=loc(m.Gemma4ForCausalLM.forward))
    assert len(report['checks'])==6
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-json');p.add_argument('--model-path');args=p.parse_args()
    report=verify(args.model_path);print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('ALL_6_FORMULAS_PASS')


if __name__=='__main__':main()
