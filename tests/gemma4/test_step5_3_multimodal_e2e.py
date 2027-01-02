"""Official masks, complete native multimodal generation, and memory gates."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse,ctypes,gc,inspect,json,math,sys,threading,time
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import Gemma4Config,AutoProcessor
from transformers.models.gemma4 import modeling_gemma4 as hf
import _infinilm
from infinilm.models.gemma4.loader import load_multimodal_model,load_vision_model
from infinilm.models.gemma4.multimodal_request import MultimodalRequest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/gemma4'));sys.path.insert(0,str(ROOT/'scripts/gemma4'))
from test_step5_1_vision_tower import metrics,clean,native_call,synthetic_tensors
from test_step4_1_ring_and_shared_kv import Guard
import test_step4_3_31b_vram_stress26 as mem
mem._infinilm=_infinilm
from hf_common import cases,prepare
OUT=ROOT/'build/gemma4-step5.3';MODEL='/data/models/gemma-4-E2B-it';MIB=1024**2

def save(n,obj):
    (OUT/(n+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def read_device(ptr,shape,dtype=torch.bfloat16):
    count=math.prod(shape);size=count*torch.empty((),dtype=dtype).element_size()
    buf=ctypes.create_string_buffer(size)
    lib=ctypes.CDLL('/opt/maca/lib/libmcruntime.so')
    lib.mcMemcpy.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
    assert lib.mcMemcpy(buf,ptr,size,2)==0
    return torch.frombuffer(bytearray(buf.raw),dtype=dtype).reshape(shape).clone()

def packet_batch(packet,ident):
    prefix=ident+'.input.'
    return {k[len(prefix):]:packet.get_tensor(k) for k in packet.keys() if k.startswith(prefix)}

def native_mask(T,S,qs,ks,W,groups=None,positions=None):
    out=torch.empty(T,S,device='cuda',dtype=torch.uint8)
    g=groups.to(device='cuda',dtype=torch.int32).contiguous() if groups is not None else None
    p=positions.to(device='cuda',dtype=torch.int32).contiguous() if positions is not None else None
    torch.cuda.synchronize()
    _infinilm.gemma4_multimodal_mask(out.data_ptr(),T,S,qs,ks,W,g.data_ptr() if g is not None else 0,p.data_ptr() if p is not None else 0)
    return out.bool().cpu()

def formulas():
    meta=json.loads((OUT/'reference.json').read_text());by_id={x['id']:x for x in meta['rows']}
    rows=[];cfgs=[]
    for ident in ['V19','V20','M_IA','M_AI']:
        row=by_id[ident]
        assert all(m['type']==0 for m in row['markers']),row['markers']
        assert all(t==3 for token,t in zip(row['input_ids'],row['mm_types']) if token==258881)
    for label in ['E2B','E4B','31B','26B-A4B']:
        cfg=Gemma4Config.from_pretrained('/data/models/gemma-4-'+label+'-it',local_files_only=True).text_config
        cfg._attn_implementation='eager'
        cfgs.append(dict(model=label,use_bidirectional_attention=cfg.use_bidirectional_attention,window=cfg.sliding_window))
        for ident in ['V01','V12','V15','V19','V20','A_LONG_30S','M_IA','M_AI']:
            row=by_id[ident];types=torch.tensor([row['mm_types']]);T=len(row['input_ids'])
            block=hf.get_block_sequence_ids_for_mask(types,torch.device('cpu'))
            grouped=torch.where(block>=0,block+1,0)[0].int()
            kw=dict(config=cfg,inputs_embeds=torch.zeros(1,T,1),attention_mask=torch.ones(1,T,dtype=torch.long),cache=None,position_ids=torch.arange(T)[None])
            if cfg.use_bidirectional_attention=='vision':truth=hf.create_masks_for_vision_model(**kw,block_sequence_ids=block)
            else:truth=hf.create_masks_for_generate(**kw)
            for kind,W in [('sliding_attention',cfg.sliding_window),('full_attention',0)]:
                expected=(truth[kind][0,0]==0)
                g=grouped if cfg.use_bidirectional_attention=='vision' else None
                actual=native_mask(T,expected.shape[-1],0,0,W,g)
                assert torch.equal(actual,expected),(label,ident,kind,int((actual!=expected).sum()))
                rows.append(dict(config=label,case=ident,layer_type=kind,T=T,mask_elements=actual.numel(),mismatches=0,
                    future_visible=int(torch.triu(actual,diagonal=1).sum())))
            # Decode group is explicitly zero; verify direct Ring slot addressing.
            qs=T+7;W=cfg.sliding_window;N=min(W,qs+1);positions=torch.arange(qs-N+1,qs+1).roll(37)
            padded=torch.nn.functional.pad(grouped,(0,8))
            actual=native_mask(1,N,qs,0,W,padded if cfg.use_bidirectional_attention=='vision' else None,positions)
            expected=((positions<=qs)&(positions>qs-W))[None]
            assert torch.equal(actual,expected),(label,ident,'ring')
    rejection=[]
    with safe_open(str(OUT/'reference.safetensors'),framework='pt') as packet:
        audio_batch=packet_batch(packet,'A_E2E_01')
    for label in ['31B','26B-A4B']:
        path='/data/models/gemma-4-'+label+'-it/config.json'
        try:MultimodalRequest(path,audio_batch)
        except (ValueError,RuntimeError) as exc:assert 'Gemma4Audio' in str(exc)
        else:raise AssertionError(('Python audio rejection missing',label))
        model=_infinilm.Gemma4ForCausalLM(path,16,True)
        try:model.prefill_multimodal([258881],[3],[],[[1,1,1]])
        except (ValueError,RuntimeError) as exc:assert 'Gemma4Audio' in str(exc)
        else:raise AssertionError(('native audio rejection missing',label))
        rejection.append(dict(model=label,python=True,native=True));del model;clean()
    x=torch.tensor([2,258880,258881,258884,262144,-1,255999,258882,256000,258883],device='cuda',dtype=torch.int64)
    e=torch.empty_like(x);p=torch.empty_like(x);torch.cuda.synchronize()
    _infinilm.gemma4_remap_ple_ids(x.data_ptr(),e.data_ptr(),p.data_ptr(),len(x),262144,258880,258881,258884,0)
    assert p.cpu().tolist()==[2,0,0,0,0,0,255999,258882,256000,258883]
    src=torch.randn(11,1536,device='cuda',dtype=torch.bfloat16);dst=torch.arange(3,25,2,device='cuda',dtype=torch.int32)
    out=torch.zeros(31,1536,device='cuda',dtype=torch.bfloat16);truth=out.clone();truth[dst.long()]=src;torch.cuda.synchronize()
    _infinilm.gemma4_scatter_rows(src.data_ptr(),dst.data_ptr(),out.data_ptr(),11,31,1536)
    assert torch.equal(out,truth)
    # Actual Softmax consumes the same composite predicate, including all-masked rows.
    attention=_infinilm.Gemma4EagerAttention();Q,K,D,T,S=2,1,16,19,19
    q=torch.randn(T,Q,D,device='cuda',dtype=torch.bfloat16);k=torch.randn(S,K,D,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k);out=torch.empty_like(q)
    groups=torch.tensor([0]+[1]*8+[0]+[2]*8+[0],device='cuda',dtype=torch.int32)
    vis=native_mask(T,S,0,0,5,groups)
    scores=(torch.einsum('tqd,skd->qts',q.float(),k.float())/4).bfloat16().float().masked_fill(~vis.to('cuda')[None],-torch.inf)
    expected=torch.einsum('qts,skd->tqd',scores.softmax(-1).bfloat16().float(),v.float()).bfloat16()
    torch.cuda.synchronize();attention.run(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),T,S,Q,K,D,0,0,5,.25,0,0,groups.data_ptr())
    torch.testing.assert_close(out,expected,rtol=.02,atol=.02)
    invalid=torch.full((S,),-1,device='cuda',dtype=torch.int32);torch.cuda.synchronize()
    attention.run(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),T,S,Q,K,D,0,0,5,.25,0,invalid.data_ptr(),groups.data_ptr())
    assert out.eq(0).all() and torch.isfinite(out).all()
    save('formulas',dict(configs=cfgs,masks=rows,ring_checks=32,scatter_max_abs=0.,remap=p.cpu().tolist(),all_masked_zero=True,
        rejection=rejection,markers={x:by_id[x]['markers'] for x in ['V19','M_IA','M_AI']},source=meta['source']))
    print('STEP_5_3_FORMULAS_PASS',len(rows),flush=True)

def divergence(tokens,row,model):
    first=next((i for i,(a,b) in enumerate(zip(tokens,row['tokens'])) if a!=b),None)
    if first is None and len(tokens)!=len(row['tokens']):first=min(len(tokens),len(row['tokens']))
    if first is None:return None
    views=model.generation_trace_views();result=dict(step=first,native_token=tokens[first] if first<len(tokens) else None,
        hf_token=row['tokens'][first] if first<len(row['tokens']) else None)
    if first<len(views):
        scores=read_device(views[first][0],(262144,));values,indices=scores.float().topk(5)
        margin=float(values[0]-values[1]);ulp=float(torch.nextafter(scores[indices[0]],torch.tensor(float('inf'),dtype=torch.bfloat16))-scores[indices[0]])
        result.update(native_top5=dict(ids=indices.tolist(),values=values.tolist()),native_margin=margin,native_margin_ulp=margin/ulp if ulp else 0.)
    if first<len(row['top5']):
        top=row['top5'][first];result['hf_top5']=top
        values=top['values'];value=torch.tensor(values[0],dtype=torch.bfloat16)
        ulp=float(torch.nextafter(value,torch.tensor(float('inf'),dtype=torch.bfloat16))-value)
        margin=values[0]-values[1];result.update(hf_margin=margin,hf_margin_ulp=margin/ulp if ulp else 0.)
    print('FIRST_DIVERGENCE',row['id'],json.dumps(result),flush=True)
    return result

def run_case(model,request,row,packet,trace=True,probes=False):
    model.enable_probes(probes)
    guard=Guard();guard.begin()
    try:ptr=request.prefill(model)
    finally:encode_copies=guard.end()
    assert encode_copies['d2h_bytes']==0,encode_copies
    logits=read_device(ptr,(1,262144));m=metrics(logits,packet.get_tensor(row['id']+'.first_logits').to(torch.bfloat16))
    before=model.multimodal_audit();feature_checks={}
    if before['vision']:assert before['vision']['peak_total_attention_workspace_bytes']<150*MIB
    if probes:
        views=model.probe_views()
        for label,key in [('merged','text_s16.embed_tokens'),('identity','text_s16.embed_tokens_per_layer'),('ple','text_s16.ple_combined')]:
            name=row['id']+'.'+label
            if name in packet.keys():
                truth=packet.get_tensor(name);v=views[key];value=read_device(v[0],v[1]).reshape_as(truth)
                feature_checks[label]=metrics(value,truth);assert feature_checks[label]['cos_sim']>.9999,(row['id'],label,feature_checks[label])
    model.enable_probes(False)
    guard.begin()
    try:tokens=model.decode_multimodal(row['limit'],[1,106],trace)
    finally:decode_copies=guard.end()
    after=model.multimodal_audit()
    assert decode_copies['max_d2h']<=8 and decode_copies['d2h_bytes']==8*len(tokens),decode_copies
    assert after['vision_encoder_call_count']==before['vision_encoder_call_count']==len(request.images)
    assert after['audio_encoder_call_count']==before['audio_encoder_call_count']==len(request.audios)
    result=dict(id=row['id'],tokens=tokens,reference=row['tokens'],strict=tokens==row['tokens'],first_logits=m,
        encode_copies=encode_copies,decode_copies=decode_copies,vision_calls=before['vision_encoder_call_count'],audio_calls=before['audio_encoder_call_count'],
        decode_vision_delta=0,decode_audio_delta=0,fusion=feature_checks,divergence=divergence(tokens,row,model) if trace else None)
    assert m['cos_sim']>.9999,result
    return result

def e2e(limit=0,case_ids=""):
    model,residency=load_multimodal_model(MODEL,2048)
    assert residency['checkpoint_ledger']==dict(raw=2011,active=1951,skipped_shared=60,text=540,vision=659,audio=752)
    assert residency['cpu_tensors']==0
    reference=json.loads((OUT/'reference.json').read_text());rows=[]
    with safe_open(str(OUT/'reference.safetensors'),framework='pt') as packet:
        for i,row in enumerate([x for x in reference['rows'] if not case_ids or x['id'] in case_ids.split(',')][:limit or None]):
            request=MultimodalRequest(Path(MODEL)/'config.json',packet_batch(packet,row['id']))
            result=run_case(model,request,row,packet,True,row['id']+'.ple' in packet.keys())
            rows.append(result);save('e2e-attempt',dict(rows=rows,residency=residency));print('NATIVE_MM',json.dumps(result),flush=True)
            del request;model.trim_memory(True);clean();model.reset_cache(2048)
    vision=[r for r in rows if r['id'].startswith('V')];audio=[r for r in rows if r['id'].startswith('A')];mixed=[r for r in rows if r['id'].startswith('M')]
    save('e2e',dict(rows=rows,residency=residency,vision_matches=sum(x['strict'] for x in vision),audio_matches=sum(x['strict'] for x in audio),mixed_matches=sum(x['strict'] for x in mixed)))
    if not limit and not case_ids:
        assert len(vision)==22 and sum(x['strict'] for x in vision)>=17
        assert len(audio)==5 and all(x['strict'] for x in audio)
        assert len(mixed)==2 and all(x['strict'] for x in mixed)
    del model;clean();print('STEP_5_3_E2E_PASS' if not limit and not case_ids else 'STEP_5_3_E2E_SUBSET_COMPLETE',len(rows),flush=True)

class PeakSampler:
    def __enter__(self):
        self.samples=[];self.stop=threading.Event()
        def sample():
            while not self.stop.is_set():
                self.samples.append(mem.smi());self.stop.wait(.2)
        self.thread=threading.Thread(target=sample);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join()
    def result(self):
        assert self.samples
        peak=max(x['used_mib'] for x in self.samples)
        assert not any('BLOCKED' in x['raw'].upper() for x in self.samples)
        assert peak<=65260,peak
        return dict(peak_mib=peak,blocked=0,sample_count=len(self.samples))


def stress_real():
    model,residency=load_multimodal_model(MODEL,2048)
    reference=json.loads((OUT/'reference.json').read_text())
    # Step 6.1: user approved V08 for the same 560-token budget. V07 stays
    # in the full endpoint suite and six-way audit with its strict FAIL evidence.
    ids=['V01','V03','V05','V08','V09'];expected={};rows=[]
    refs={x['id']:x for x in reference['rows']}
    with safe_open(str(OUT/'reference.safetensors'),framework='pt') as packet:
        # Warm every actual geometry before recording a static memory baseline.
        for ident in ids:
            request=MultimodalRequest(Path(MODEL)/'config.json',packet_batch(packet,ident))
            expected[ident]=request.generate(model,16,[1,106])
            del request;model.trim_memory(True);clean();model.reset_cache(2048)
        capacity_warm=[]
        for _ in range(2):
            mem.warm_capacities(model);model.trim_memory(True);clean();capacity_warm.append(mem.settled_smi())
        assert abs(capacity_warm[-1]['used_mib']-capacity_warm[-2]['used_mib'])<=2
        assert abs(capacity_warm[-1]['sdk']['free_bytes']-capacity_warm[-2]['sdk']['free_bytes'])<=2*MIB
        static=capacity_warm[-1]
        for i in range(26):
            target=[512,2048,16][i%3];ident=ids[i%5];row=refs[ident]
            print('STRESS_REAL_START',i+1,ident,target,'allocate',flush=True)
            model.reset_cache(target);model.materialize_memory_plan()
            target_alloc=mem.settled_smi();model.trim_memory(True)
            mem.settled_smi(static);model.reset_cache(target)
            print('STRESS_REAL_PHASE',i+1,'prepare-request',flush=True)
            request=MultimodalRequest(Path(MODEL)/'config.json',packet_batch(packet,ident))
            rejected=False;execute=target
            if len(request.ids)+16>target:
                before=model.multimodal_audit()
                try:request.generate(model,16,[1,106])
                except ValueError as e:
                    assert 'capacity' in str(e);rejected=True
                else:raise AssertionError(('expected capacity rejection',ident,target))
                after=model.multimodal_audit()
                for key in ['vision_encoder_call_count','audio_encoder_call_count']:
                    assert before[key]==after[key],(key,before,after)
                execute=512 if len(request.ids)+16<=512 else 2048
                model.reset_cache(execute)
            guard=Guard()
            print('STRESS_REAL_PHASE',i+1,'native-generation',flush=True)
            with PeakSampler() as sampler:
                guard.begin()
                try:tokens=request.generate(model,16,[1,106])
                finally:copies=guard.end()
            assert tokens==expected[ident],(i,ident,tokens,expected[ident])
            assert tokens==row['tokens'],('stress generation differs from HF',i,ident,tokens,row['tokens'])
            assert copies['max_d2h']==8 and copies['d2h_bytes']==8*len(tokens),copies
            audit=model.multimodal_audit()
            assert audit['vision_encoder_call_count']==len(request.images)
            assert audit['audio_encoder_call_count']==0
            del request;model.trim_memory(True);clean();after=mem.settled_smi(static)
            result=dict(round=i+1,case=ident,target_capacity=target,target_allocation_mib=target_alloc['used_mib'],
                capacity_rejected=rejected,execution_capacity=execute,image_budget=[70,140,280,560,1120][i%5],image_tokens=row['image_tokens'],tokens=tokens,
                native_repeat_exact=True,hf_strict=tokens==row['tokens'],after_trim_mib=after['used_mib'],
                copies=copies,**sampler.result())
            rows.append(result);save('stress-real-attempt',dict(static=static,rows=rows));print('STRESS_REAL',json.dumps(result),flush=True)
    save('stress-real',dict(static=static,rows=rows,residency=residency,capacity_warmup=capacity_warm,pretrained_weights=True,oom=0,drift=0))
    del model;clean();print('STEP_5_3_STRESS_REAL_PASS',len(rows),flush=True)


def stress_physical():
    path='/data/models/gemma-4-31B-it';config=Gemma4Config.from_pretrained(path,local_files_only=True)
    native=_infinilm.Gemma4VisionEncoder(path+'/config.json')
    tensors=synthetic_tensors(config,native.expected_weights());del native
    native,residency=load_vision_model(path,tensors);del tensors;clean()
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    # The five original image-budget settings are 70,140,280,560,1120.
    inputs=[]
    for i in [0,2,4,6,8]:
        batch=prepare(processor,cases()['vision'][i],'vision')
        inputs.append((batch['pixel_values'][0].to(torch.bfloat16).float(),batch['image_position_ids'][0]))
    expected=[]
    for pixels,pos in inputs:
        with PeakSampler():
            out,tower,_=native_call(native,pixels,pos,config.text_config.hidden_size)
        assert torch.isfinite(out).all();expected.append(out.cpu().clone())
        del out,tower;clean();native.trim_memory()
    # A second maximum-shape encode verifies that SDK lazy allocations plateau.
    with PeakSampler():
        out,tower,_=native_call(native,*inputs[-1],config.text_config.hidden_size)
    del out,tower;clean();native.trim_memory()
    payload=62546173024;weight_bytes=residency['weights']['device_bytes']
    # Warm the actual decoder stream before reserving the static occupancy.
    # Full memory-plan materialization must happen while the large placeholder
    # is absent, so it cannot collide with the physical pressure allocation.
    harness=_infinilm.Gemma4MemoryHarness(path+'/config.json',0,16)
    capacity_warm=[]
    for _ in range(2):
        mem.warm_capacities(harness.model);harness.model.trim_memory(True);clean();capacity_warm.append(mem.settled_smi())
    assert abs(capacity_warm[-1]['used_mib']-capacity_warm[-2]['used_mib'])<=2
    assert abs(capacity_warm[-1]['sdk']['free_bytes']-capacity_warm[-2]['sdk']['free_bytes'])<=2*MIB
    combined_warm=[]
    for repeat in range(2):
        for cap,j in [(512,0),(2048,4),(16,2)]:
            harness.model.reset_cache(cap);harness.model.cache_audit()
            with PeakSampler():
                out,tower,_=native_call(native,*inputs[j],config.text_config.hidden_size)
                assert torch.isfinite(out).all()
            assert torch.equal(out.cpu(),expected[j])
            del out,tower;clean();native.trim_memory();harness.model.trim_memory(True)
        combined_warm.append(mem.settled_smi())
    assert abs(combined_warm[-1]['used_mib']-combined_warm[-2]['used_mib'])<=2
    assert abs(combined_warm[-1]['sdk']['free_bytes']-combined_warm[-2]['sdk']['free_bytes'])<=2*MIB
    harness.reserve_static_placeholder(payload-weight_bytes)
    harness.model.trim_memory(True);before=mem.settled_smi();gap=60996-before['used_mib']
    assert gap>=0,before
    harness.reserve_static_guard(gap*MIB);static=mem.settled_smi()
    assert abs(static['used_mib']-60996)<=2,static
    rows=[]
    for i in range(26):
        target=[512,2048,16][i%3];j=i%5;pixels,pos=inputs[j]
        harness.model.reset_cache(target)
        cache=harness.model.cache_audit()
        with PeakSampler() as sampler:
            out,tower,audit=native_call(native,pixels,pos,config.text_config.hidden_size)
            assert torch.isfinite(out).all()
        assert torch.equal(out.cpu(),expected[j]),('physical output drift',i,j)
        peak=sampler.result()
        del out,tower;clean();native.trim_memory();harness.model.trim_memory(True)
        after=mem.settled_smi(static)
        result=dict(round=i+1,capacity=target,patches=len(pixels),image_budget=[70,140,280,560,1120][j],
            actual_soft_tokens=len(expected[j]),layers=config.vision_config.num_hidden_layers,
            output_exact=True,after_trim_mib=after['used_mib'],cache=cache,audit=audit,**peak)
        rows.append(result);save('stress-physical-attempt',dict(static=static,rows=rows))
        print('STRESS_PHYSICAL',json.dumps({k:v for k,v in result.items() if k not in ['cache','audit']}),flush=True)
    save('stress-physical',dict(static=static,rows=rows,pretrained_weights=False,synthetic_weights=True,
        static_payload_bytes=payload,vision_weight_bytes=weight_bytes,placeholder_bytes=payload-weight_bytes,
        guard_mib=gap,capacity_warmup=capacity_warm,combined_warmup=combined_warm,oom=0,blocked=0,drift=0,residency=residency))
    del native,harness,processor;clean();print('STEP_5_3_STRESS_PHYSICAL_PASS',len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['formulas','e2e','stress-real','stress-physical'],required=True);parser.add_argument('--limit',type=int,default=0);parser.add_argument('--case-ids',default='');args=parser.parse_args()
    torch.set_num_threads(8);torch.manual_seed(20260404)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=='formulas':formulas()
    elif args.mode=='e2e':e2e(args.limit,args.case_ids)
    elif args.mode=='stress-real':stress_real()
    else:stress_physical()
