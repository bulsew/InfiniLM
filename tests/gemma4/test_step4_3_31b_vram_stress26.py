"""Real device pool/reset tests; the large model uses explicitly labeled occupancy."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'build/gemma4-step4.3'
MIB=1024**2

def smi():
    text=subprocess.check_output(['mx-smi'],text=True)
    return dict(used_mib=int(re.search(r'(\d+)\s*/\s*\d+\s*MiB',text).group(1)),raw=text,
                sdk=_infinilm.gemma4_physical_memory_info())

def settled_smi(expected=None):
    # mx-smi telemetry can lag the synchronous SDK allocation/free counters.
    # Keep the tested allocation state unchanged while waiting for a plateau.
    start=time.monotonic();samples=[];equal=0;previous=None
    while True:
        row=smi();samples.append(dict(used_mib=row['used_mib'],free_bytes=row['sdk']['free_bytes']))
        key=(row['used_mib'],row['sdk']['free_bytes'])
        equal=equal+1 if key==previous else 0;previous=key
        matches=expected is None or (abs(row['used_mib']-expected['used_mib'])<=2 and abs(row['sdk']['free_bytes']-expected['sdk']['free_bytes'])<=2*MIB)
        if time.monotonic()-start>=1.1 and equal>=2 and matches:
            row['sampling_ms']=(time.monotonic()-start)*1000;row['samples']=samples;return row
        if time.monotonic()-start>8:raise AssertionError(('physical memory did not settle',expected,samples))
        time.sleep(.1)

def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def pool_test():
    p=_infinilm.Gemma4ReusableMemoryPool()
    p.exercise_threads(4,1000)
    assert p.stats()['in_use_blocks']==0
    p.trimMemory()
    sizes=[32*MIB,64*MIB,128*MIB,32*MIB,64*MIB,128*MIB]
    warm=[p.allocate(n) for n in sizes]
    for ptr in warm:p.deallocate(ptr)
    p.trimMemory()
    before=settled_smi()
    ptrs=[p.allocate(n) for n in sizes]
    allocated=settled_smi()
    for ptr in ptrs:p.deallocate(ptr)
    cached=p.stats();assert cached['in_use_blocks']==cached['in_use_bytes']==0 and cached['cached_free_bytes']==sum(sizes)
    count=cached['driver_alloc_count'];q=p.allocate(sizes[0]);assert q in ptrs and p.stats()['driver_alloc_count']==count;p.deallocate(q)
    p.trimMemory();trimmed=p.stats();after=settled_smi(before)
    save('pool-attempt.json',dict(before=before,allocated=allocated,after=after,cached=cached,trimmed=trimmed))
    print('POOL_PHYSICAL',before['used_mib'],allocated['used_mib'],after['used_mib'],before['sdk'],after['sdk'],flush=True)
    assert trimmed['cached_free_bytes']==trimmed['cached_free_blocks']==0
    assert trimmed['last_trim_freed_bytes']==sum(sizes)
    assert abs(before['used_mib']-after['used_mib'])<=2
    assert abs(before['sdk']['free_bytes']-after['sdk']['free_bytes'])<=2*MIB
    row=dict(before=before,allocated=allocated,cached=cached,trimmed=trimmed,after=after,threads=4,thread_operations=4000,reuse_verified=True)
    save('pool.json',row);print('POOL_TRIM_PASS',json.dumps({k:v for k,v in row.items() if k not in ['before','allocated','after']}),flush=True)
    del p;gc.collect()

def warm_capacities(model,reference=None):
    for cap in [512,2048,16]:
        model.reset_cache(cap)
        if reference:assert model.generate(reference['prompt_ids'],4,[1,106])==reference['expected']
        model.materialize_memory_plan()
        model.reset_cache(cap)
        model.trim_memory(True)

def short_reference():
    from transformers import Gemma4ForConditionalGeneration,AutoTokenizer
    path='/data/models/gemma-4-E2B-it'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    prompt=tok.apply_chat_template([{'role':'user','content':'Hello'}],tokenize=True,
                                  add_generation_prompt=True,enable_thinking=False,return_dict=True)['input_ids']
    assert 1<=len(prompt)<=12 and len(prompt)+4<=16,prompt
    hf=Gemma4ForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
        attn_implementation={'text_config':'eager','vision_config':'eager','audio_config':'eager'}).eval().to('cuda')
    ids=torch.tensor([prompt],device='cuda')
    with torch.inference_mode():out=hf.generate(input_ids=ids,max_new_tokens=4,do_sample=False,use_cache=True)
    expected=out[0,len(prompt):].cpu().tolist()
    del hf,ids,out;gc.collect();torch.cuda.empty_cache()
    return dict(prompt_ids=prompt,expected=expected,max_new_tokens=4,eos_token_ids=[1,106],reference='HF eager BF16')

def pointers(m):return [(r['k_ptr'],r['v_ptr'],r['slot_pos_ptr']) for r in m.cache_audit()['layers']]

def cycles(model,kind,static,reference=None):
    from test_step4_1_ring_and_shared_kv import Guard
    guard=Guard()
    result=[]
    for i in range(26):
        target=[512,2048,16][i%3]
        samples=[]
        def observed(report):
            sample=settled_smi(static);sample['reset']=report;samples.append(sample)
            assert report['after_trim_pool']['cached_free_bytes']==report['after_trim_pool']['cached_free_blocks']==0
            assert report['after_trim_pool']['in_use_bytes']==report['after_trim_pool']['in_use_blocks']==0
            assert abs(sample['used_mib']-static['used_mib'])<=2,(kind,i,static['used_mib'],sample['used_mib'])
            assert abs(sample['sdk']['free_bytes']-static['sdk']['free_bytes'])<=2*MIB
        model.reset_cache_audited(target,observed)
        assert len(samples)==1
        generated=None
        if reference:
            generated=model.generate(reference['prompt_ids'],4,reference['eos_token_ids'])
            assert generated==reference['expected'],(i,target,generated,reference)
        model.materialize_memory_plan()
        peak=settled_smi();before_ptr=pointers(model);before_attention=model.attention_workspace_audit()
        assert abs(peak['used_mib']-(static['used_mib']+(static['sdk']['free_bytes']-peak['sdk']['free_bytes'])/MIB))<=2
        guard.begin();timing=model.timed_reset_cache(target);timing['observed_driver_calls']=guard.end()
        after_attention=model.attention_workspace_audit()
        assert timing['fast_path'] and timing['driver_malloc_delta']==timing['driver_free_delta']==0,timing
        assert pointers(model)==before_ptr and before_attention['workspace_ptr']==after_attention['workspace_ptr']
        assert timing['observed_driver_calls']['allocs']==timing['observed_driver_calls']['frees']==0,timing
        assert timing['ms']<.3,(kind,i,timing)
        trim=samples[0]['reset']['after_trim_pool']
        old=samples[0]['reset']['old_capacity']
        if old==2048 and target==16:
            assert trim['last_trim_ms']<5.,trim
            if not reference:assert 3000<=trim['last_trim_freed_bytes']/MIB<=3950,trim
        if not reference and target==2048:assert peak['used_mib']<=65260,peak['used_mib']
        row=dict(round=i+1,old_capacity=old,capacity=target,after_trim=samples[0],peak=peak,same_capacity=timing,
                 trimmed_mib=trim['last_trim_freed_bytes']/MIB,trim_ms=trim['last_trim_ms'],generated=generated,
                 attention=after_attention,plan=model.memory_plan(target))
        result.append(row);save(kind+'-rounds.json',dict(static=static,rounds=result))
        print('VRAM_ROUND',kind,i+1,'cap',target,'static',samples[0]['used_mib'],'peak',peak['used_mib'],
              'same_ms',timing['ms'],'trim_ms',trim['last_trim_ms'],'freed_mib',row['trimmed_mib'],flush=True)
    return result

def real_model_test():
    from infinilm.models import load_model
    reference=short_reference();save('short-reference.json',reference)
    model,audit=load_model('/data/models/gemma-4-E2B-it',max_seq_len=16)
    assert model.generate(reference['prompt_ids'],4,[1,106])==reference['expected']
    warm_capacities(model,reference);model.trim_memory(True);static=settled_smi();model.reset_cache(16)
    rows=cycles(model,'e2b',static,reference)
    post=model.generate(reference['prompt_ids'],4,[1,106]);assert post==reference['expected']
    model.trim_memory(True);after=settled_smi(static);assert abs(after['used_mib']-static['used_mib'])<=2
    result=dict(warmup_capacities=[512,2048,16],reference=reference,post_stress_generated=post,weight_audit=audit,static=static,rounds=rows,after=after,
                same_median_ms=statistics.median(r['same_capacity']['ms'] for r in rows),
                same_max_ms=max(r['same_capacity']['ms'] for r in rows))
    save('e2b.json',result);del model;gc.collect();torch.cuda.empty_cache()
    print('STEP_4_3_REAL_MODEL_26_PASS',flush=True)

def official_static_size():
    from transformers import Gemma4Config,Gemma4ForConditionalGeneration
    config=Gemma4Config.from_pretrained('/data/models/gemma-4-31B-it',local_files_only=True)
    with torch.device('meta'):model=Gemma4ForConditionalGeneration(config).to(dtype=torch.bfloat16)
    count=sum(p.numel() for p in model.parameters());del model
    return count,count*2

def placeholder_test(target):
    count,bytes=official_static_size()
    harness=_infinilm.Gemma4MemoryHarness('/data/models/gemma-4-31B-it/config.json',bytes,16)
    model=harness.model;warm_capacities(model);model.trim_memory(True);without_guard=settled_smi()
    # Additional occupancy is reported separately from the exact BF16 weights.
    # It enforces the requested physical headroom instead of mislabeling extra
    # bytes as parameters when the exact architecture count differs.
    reserve=max(0,target-without_guard['used_mib'])*MIB
    calibration=[]
    for _ in range(3):
        harness.reserve_static_guard(reserve)
        static=settled_smi();calibration.append(dict(reserve_bytes=reserve,measured_mib=static['used_mib']))
        if abs(static['used_mib']-target)<=2:break
        reserve=max(0,reserve+(target-static['used_mib'])*MIB)
    assert abs(static['used_mib']-target)<=2,(target,static)
    model.reset_cache(16)
    rows=cycles(model,'placeholder',static)
    caught=None;before=model.memory_pool_stats()
    try:model.reset_cache(4096)
    except RuntimeError as e:caught=str(e)
    assert caught and '[Gemma4Memory]' in caught and 'precheck rejected' in caught,caught
    after=model.memory_pool_stats();assert after['in_use_blocks']==after['cached_free_blocks']==after['in_use_bytes']==after['cached_free_bytes']==0
    assert after['driver_alloc_count']==before['driver_alloc_count']
    refused=settled_smi(static);assert abs(refused['used_mib']-static['used_mib'])<=2
    rejection_report=model.memory_last_reset()
    model.reset_cache(16);model.trim_memory(True)
    result=dict(warmup_capacities=[512,2048,16],guard_calibration=calibration,real_weights_downloaded=False,official_unique_parameters=count,static_weight_equivalent_bytes=bytes,
                extra_static_guard_bytes=reserve,without_guard=without_guard,static=static,rounds=rows,
                same_median_ms=statistics.median(r['same_capacity']['ms'] for r in rows),same_max_ms=max(r['same_capacity']['ms'] for r in rows),
                rejection=dict(message=caught,stats=after,memory=refused,report=rejection_report),recovery_after_rejection=True)
    save('placeholder.json',result)
    del model,harness;gc.collect();torch.cuda.empty_cache()
    print('STEP_4_3_PLACEHOLDER_26_PASS',caught,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['pool','real','placeholder','all'],default='all');p.add_argument('--static-target-mib',type=int,default=60996);a=p.parse_args()
    if a.part=='all':
        for part in ['pool','real','placeholder']:
            print('STRESS_SUBPROCESS',part,flush=True)
            subprocess.run([sys.executable,'-u',__file__,'--part',part,'--static-target-mib',str(a.static_target_mib)],check=True)
        print('STEP_4_3_STRESS_PASS',flush=True);sys.exit(0)
    import torch
    import _infinilm
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8);torch.manual_seed(20260443)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    if a.part in ['pool','all']:pool_test()
    if a.part in ['real','all']:real_model_test()
    if a.part in ['placeholder','all']:placeholder_test(a.static_target_mib)
    print('STEP_4_3_STRESS_PASS',flush=True)
