"""Isolated full-attention raw-K value branch, tested against the official module."""
import json
from pathlib import Path
import tempfile
import torch
from transformers import Gemma4Config
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention, Gemma4TextRotaryEmbedding, KVSharingDict
import _infinilm
from test_step3_2_layerwise_dense import download, metric


def run():
    torch.manual_seed(20260404);torch.set_num_threads(8)
    raw=dict(model_type='gemma4',vision_config=None,audio_config=None,text_config=dict(
        model_type='gemma4_text',hidden_size=64,num_hidden_layers=1,num_attention_heads=2,
        num_key_value_heads=1,num_global_key_value_heads=1,head_dim=16,global_head_dim=16,
        intermediate_size=128,hidden_size_per_layer_input=0,attention_k_eq_v=True,
        layer_types=['full_attention'],num_kv_shared_layers=0,attention_dropout=0.,rms_norm_eps=1e-6,
        rope_parameters={'full_attention':dict(rope_type='proportional',rope_theta=1000000.,partial_rotary_factor=.25)}))
    config=Gemma4Config.from_dict(raw).text_config
    config._attn_implementation='eager'
    official=Gemma4TextAttention(config,0).eval().to(device='cuda',dtype=torch.bfloat16)
    with torch.no_grad():
        # A nonunit key weight makes an incorrect post-k_norm value branch visible.
        official.k_norm.weight.copy_(torch.linspace(.2,2.5,16,device='cuda').bfloat16())
    rope=Gemma4TextRotaryEmbedding(config).to('cuda')
    x=torch.randn(1,7,64,device='cuda',dtype=torch.bfloat16).contiguous()
    positions=torch.arange(7,device='cuda').unsqueeze(0)
    cos,sin=rope(x,positions,'full_attention')
    mask=torch.full((1,1,7,7),torch.finfo(torch.bfloat16).min,device='cuda',dtype=torch.bfloat16).triu(1)
    with torch.inference_mode():
        ref,_=official(x,(cos,sin),mask,KVSharingDict())
    with tempfile.TemporaryDirectory(prefix='gemma4-keqv-') as folder:
        path=Path(folder)/'config.json';path.write_text(json.dumps(raw))
        factory_weights=_infinilm.gemma4_factory_smoke(str(path))
        assert factory_weights>0
        native=_infinilm.Gemma4ForCausalLM(str(path),32)
        for name,w in official.state_dict().items():
            if name.endswith('v_norm.weight'):continue
            cpu=w.detach().cpu().contiguous();key='model.language_model.layers.0.self_attn.'+name
            native.allocate_weight_on_device(key,list(cpu.shape));native.copy_weight_slice_h2d(key,cpu.data_ptr(),0,cpu.numel()*2)
        pointer=native.attention_test(0,x.data_ptr(),7)
        actual=download(pointer,[1,7,64]);m=metric(actual,ref.cpu());m['factory_weight_slots']=factory_weights
    assert m['cos_sim']>.99999,m
    print('KEQV_RAW_KEY_BRANCH_PASS',json.dumps(m),flush=True)
    return m


if __name__=='__main__':
    m=run();Path('build/gemma4-step3.2/keqv.json').write_text(json.dumps(m,indent=2)+'\n')
