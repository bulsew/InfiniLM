"""Exercise the real InferEngine -> RankWorker -> model memory command route."""
import gc
import json
from pathlib import Path
import torch
import _infinilm

text=dict(model_type='gemma4_text',hidden_size=64,vocab_size=128,num_hidden_layers=1,
          num_attention_heads=2,num_key_value_heads=1,num_global_key_value_heads=1,
          head_dim=16,global_head_dim=16,intermediate_size=128,hidden_size_per_layer_input=0,
          layer_types=['full_attention'],max_position_embeddings=4096,num_kv_shared_layers=0,
          attention_k_eq_v=True,hidden_activation='gelu_pytorch_tanh',rms_norm_eps=1e-6,
          rope_parameters={'full_attention':dict(rope_type='proportional',rope_theta=1000000.,partial_rotary_factor=.25)})
raw=dict(text,model_type='gemma4',dtype='bfloat16',text_config=text,vision_config=None,audio_config=None)
e=_infinilm.InferEngine(json.dumps(raw),_infinilm.DistConfig(1),_infinilm._core.Device.Type.METAX,
                       _infinilm.StaticKVCacheConfig(1,16),False,'default')
before=e.memory_pool_stats();assert len(before)==1 and before[0]['in_use_bytes']>0
e.reset_cache(_infinilm.StaticKVCacheConfig(1,64))
grown=e.memory_pool_stats();assert grown[0]['in_use_bytes']>before[0]['in_use_bytes']
e.reset_cache(16)
shrunk=e.memory_pool_stats();assert shrunk[0]['in_use_bytes']==before[0]['in_use_bytes']
e.trim_memory();trimmed=e.memory_pool_stats();assert trimmed[0]['cached_free_bytes']==0
result=dict(before=before,grown=grown,shrunk=shrunk,trimmed=trimmed,
            reset_cache_config_and_integer=True,owner_worker_commands=True)
Path('build/gemma4-step4.3/engine.json').write_text(json.dumps(result,indent=2)+'\n')
del e;gc.collect()
print('STEP_4_3_ENGINE_MEMORY_PASS',json.dumps(result),flush=True)
