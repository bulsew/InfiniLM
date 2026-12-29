"""Physical allocation, actual long-context native inference and HF spot checks."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import ctypes
import gc
import inspect
import json
from pathlib import Path
import re
import tempfile

import torch
import torch.nn.functional as F
import _infinilm
from infinilm.models import load_model

ROOT=Path(__file__).resolve().parents[2]
MODELS=['gemma-4-E2B-it','gemma-4-E4B-it','gemma-4-31B-it','gemma-4-26B-A4B-it']


class Guard:
    def __init__(self):
        self.lib=ctypes.CDLL(None)
        for k in ['d2h','d2h_bytes','max_d2h','h2d_bytes','allocs','frees']:
            getattr(self.lib,'cache_guard_'+k).restype=ctypes.c_uint64
    def begin(self):self.lib.cache_guard_begin()
    def end(self):
        self.lib.cache_guard_end()
        return {k:getattr(self.lib,'cache_guard_'+k)() for k in ['d2h','d2h_bytes','max_d2h','h2d_bytes','allocs','frees']}


def boundary():
    from transformers.masking_utils import sliding_window_causal_mask_function,sliding_window_overlay
    fn=sliding_window_causal_mask_function(512)
    rows=[]
    for q in [0,511,512,513,1024]:
        k=torch.arange(1100)
        visible=fn(torch.tensor(0),torch.tensor(0),torch.tensor(q),k)
        assert torch.equal(visible,(k<=q)&(q-k<512))
        # Equal scores make all and only unmasked weights nonzero.
        weights=torch.softmax(torch.zeros(1100).masked_fill(~visible,-float('inf')),0)
        count=int(torch.count_nonzero(weights));assert count==min(q+1,512)
        rows.append(dict(q_pos=q,visible_keys=count,first=int(k[visible][0]),last=int(k[visible][-1])))
    audit={}
    for f in [sliding_window_overlay,sliding_window_causal_mask_function]:
        lines,start=inspect.getsourcelines(f)
        audit[f.__name__]=dict(path=inspect.getfile(f),first_line=start,last_line=start+len(lines)-1,source=''.join(lines))
    return dict(inequality='0 <= q_pos-kv_pos < W',rows=rows,source=audit)


def pointers(a):return [(r['owned_k_ptr'],r['owned_v_ptr'],r['slot_pos_ptr']) for r in a['layers']]


def ledgers(models_root,guard):
    result=[]
    for name in MODELS:
        path=Path(models_root)/name/'config.json';cfg=_infinilm.gemma4_parse_config(str(path))
        small=_infinilm.Gemma4KVCache(str(path),1024);large=_infinilm.Gemma4KVCache(str(path),4096)
        a,b=small.audit(),large.audit()
        expected_slide=sum(4*s['sliding_window']*s['num_kv_heads']*s['head_dim'] for s in cfg['layer_specs'] if s['owns_kv'] and s['is_sliding'])
        per_global=sum(4*s['num_kv_heads']*s['head_dim'] for s in cfg['layer_specs'] if s['owns_kv'] and not s['is_sliding'])
        assert a['sliding_bytes']==b['sliding_bytes']==expected_slide
        assert a['global_bytes']==1024*per_global and b['global_bytes']==4096*per_global
        assert a['shared_bytes']==b['shared_bytes']==0
        owner_positions=[r['slot_pos_ptr'] for r in b['layers'] if r['owns_kv'] and r['is_sliding']]
        assert len(set(owner_positions))==len(owner_positions)
        for r in b['layers']:
            source=b['layers'][r['source']]
            assert large.get_layer_kv(r['layer_idx'])==large.get_layer_kv(r['source'])
            assert r['k_ptr']==source['k_ptr'] and r['v_ptr']==source['v_ptr']
            if not r['owns_kv']:assert r['physical_bytes']==r['owned_k_ptr']==r['owned_v_ptr']==0
        if name=='gemma-4-31B-it':assert expected_slide==838860800
        before=large.audit();guard.begin();timing=large.benchmark_resets(100);observed=guard.end();after=large.audit()
        assert pointers(before)==pointers(after) and before['allocation_count']==after['allocation_count']
        assert observed['allocs']==observed['frees']==observed['h2d_bytes']==0,observed
        assert timing['max_ms']<.3,timing
        for s in cfg['layer_specs']:
            if s['owns_kv'] and s['is_sliding']:
                p=after['layers'][s['layer_idx']]['slot_pos_ptr']
                dest=torch.empty(s['sliding_window'],dtype=torch.int32)
                rt=ctypes.CDLL('/opt/maca/lib/libmcruntime.so');rt.mcMemcpy.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
                assert rt.mcMemcpy(dest.data_ptr(),p,dest.numel()*4,2)==0
                assert bool((dest==-1).all())
        row=dict(model=name,capacity_1024={k:v for k,v in a.items() if k!='layers'},capacity_4096={k:v for k,v in b.items() if k!='layers'},
                 shared_layers=sum(not r['owns_kv'] for r in b['layers']),reset_timing=timing,reset_copy_audit=observed,shared_pointer_equality=True)
        result.append(row);print('KV_LEDGER_PASS',json.dumps(row),flush=True)
        del small,large;gc.collect()
    return result


def kernel_boundaries():
    # Small actual device cache with W=1024; no model weights required.
    raw=dict(model_type='gemma4',text_config=dict(num_hidden_layers=2,hidden_size=32,num_attention_heads=2,num_key_value_heads=1,
        head_dim=16,global_head_dim=16,hidden_size_per_layer_input=0,layer_types=['sliding_attention','full_attention'],sliding_window=1024))
    output=[]
    with tempfile.TemporaryDirectory(prefix='gemma4-ring-') as folder:
        path=Path(folder)/'config.json';path.write_text(json.dumps(raw))
        for initial,steps in [(1023,3),(2048,2)]:
            cache=_infinilm.Gemma4KVCache(str(path),4096)
            # Both layers have identical K/D geometry in this fixture.
            k=torch.arange((initial+steps)*16,device='cuda').reshape(-1,1,16).remainder(127).bfloat16().contiguous()
            v=(-k).contiguous()
            cache.append_test(k.data_ptr(),v.data_ptr(),initial)
            for appended in range(steps+1):
                total=initial+appended
                actual_k=torch.empty((2,min(total,1024),16),device='cuda',dtype=torch.bfloat16)
                actual_v=torch.empty_like(actual_k);scores=torch.zeros((2,1,min(total,1024)),device='cuda',dtype=torch.bfloat16)
                count=cache.gather_test(0,actual_k.data_ptr(),actual_v.data_ptr(),scores.data_ptr())
                refk=k[:total][-1024:].transpose(0,1).expand(2,-1,-1).contiguous()
                refv=v[:total][-1024:].transpose(0,1).expand(2,-1,-1).contiguous()
                assert torch.equal(actual_k,refk) and torch.equal(actual_v,refv)
                assert bool((scores==0).all()) and count==min(total,1024)
                assert cache.audit()['prefill_transient_bytes']==0
                output.append(dict(last_absolute_pos=total-1,window=1024,max_abs=0.,bitwise_equal=True))
                if appended<steps:cache.append_test(k[total:total+1].data_ptr(),v[total:total+1].data_ptr(),1)
    print('W1024_KERNEL_BOUNDARIES_PASS',json.dumps(output),flush=True)
    return output


def hf_spot_checks(models_root,prompts,paired,model):
    from test_step3_2_layerwise_dense import download,metric
    from transformers import Gemma4ForConditionalGeneration
    hf=Gemma4ForConditionalGeneration.from_pretrained(str(Path(models_root)/MODELS[0]),local_files_only=True,dtype=torch.bfloat16,
        attn_implementation={'text_config':'eager','vision_config':'eager','audio_config':'eager'}).eval().to('cuda')
    result=[]
    for length in [513,600,1050]:
        ids=torch.tensor([prompts[length]],device='cuda',dtype=torch.int64)
        model.reset_cursor_only()
        pointer=model.forward_logits_at_last_token(prompts[length])
        native_logits=download(pointer,[262144])
        with torch.inference_mode():
            reference_logits=hf(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].cpu()
            generated=hf.generate(input_ids=ids,max_new_tokens=2,do_sample=False,use_cache=True)
        actual=generated[0,ids.shape[1]:].cpu().tolist();native=paired[length]['token_ids'][:len(actual)]
        assert actual==native,(length,actual,native)
        numeric=metric(native_logits,reference_logits)
        assert numeric['cos_sim']>.9999 and numeric['finite'],numeric
        assert int(native_logits.float().argmax())==int(reference_logits.float().argmax())
        row=dict(prefill_tokens=length,hf_tokens=actual,native_tokens=native,exact_token_match=True,logit_comparison=numeric)
        result.append(row);print('HF_EAGER_SPOT_PASS',json.dumps(row),flush=True)
    del hf;gc.collect();torch.cuda.empty_cache()
    return result


def main(args):
    torch.manual_seed(20260404);torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    report=dict(boundary=boundary());guard=Guard()
    out=Path(args.output_json);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    report['ledgers']=ledgers(args.models_root,guard);save()
    report['kernel_boundaries']=kernel_boundaries();save()
    if args.ledger_only:return
    model,audit=load_model(str(Path(args.models_root)/MODELS[0]),max_seq_len=2048);report['weight_audit']=audit
    suite=json.loads((ROOT/'artifacts/gemma4_golden/E2B/golden_suite_E2B.json').read_text())
    base=next(c for c in suite['cases'] if c['id']=='T01')['prompt_token_ids']
    # Real tokenizer IDs, repeated deterministically to exercise long contexts.
    prompts={n:([base[0]]+(base[1:-4]*((n//len(base[1:-4]))+2)))[:n] for n in [511,512,513,600,1023,1050]}
    report['paired_cases']=[];paired={}
    for length,prompt in prompts.items():
        assert len(prompt)==length
        case=_infinilm.gemma4_compare_linear(model,prompt,64)
        assert case['bitwise_equal'] and case['max_abs']==0 and case['compared_logit_rows']==65
        assert case['prefill_transient_bytes_after_prefill']==case['final_cache_audit']['prefill_transient_bytes']==0
        if length>512:assert case['peak_transient_bytes']>0
        paired[length]=case;report['paired_cases'].append(case);save()
        print('RING_LINEAR_DENSE_PASS',length,'rows',65,'max_abs',0.,'transient_peak',case['peak_transient_bytes'],flush=True)
    guard.begin();tokens=model.generate(base,16,[1,106]);observed=guard.end()
    assert observed['max_d2h']==8 and observed['d2h_bytes']==len(tokens)*8,observed
    report['hot_decode_copy_audit']=observed;save()
    report['hf_spot_checks']=hf_spot_checks(args.models_root,prompts,paired,model);save()
    del model;gc.collect()
    matches=[];launches=checks=0
    for path in (ROOT/'csrc/models/gemma4').rglob('*'):
        if not path.is_file():continue
        text=path.read_text()
        if re.search(r'E2B|E4B|31B|26B|INFINI_DEVICE_CPU',text,re.I):matches.append(str(path))
        if path.suffix=='.maca':
            count=text.count('<<<');checked=len(re.findall(r'>>>\s*\([^;]*;\s*GEMMA4_CHECK_KERNEL_LAUNCH\(',text))
            assert count==checked,(path,count,checked)
            launches+=count;checks+=checked
    assert not matches,matches
    report['source_audit']=dict(model_name_matches=0,cpu_fallback_matches=0,launch_sites=launches,checked_launch_sites=checks)
    save();print('STEP_4_1_CACHE_GATES_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models-root',default='/data/models');p.add_argument('--output-json',default='build/gemma4-step4.1/cache.json');p.add_argument('--ledger-only',action='store_true');main(p.parse_args())
