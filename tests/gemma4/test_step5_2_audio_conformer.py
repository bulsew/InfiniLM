"""Independent frontend, real MetaX audio encoding and unsupported-input gates."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse
import gc
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoProcessor,Gemma4Config
from transformers.models.gemma4 import modeling_gemma4 as hf
import _infinilm
from infinilm.models.gemma4.audio_frontend import Gemma4AudioFrontend
from infinilm.models.gemma4.audio_request import validate_audio_request,generate_checked,AudioPrefillState
from infinilm.models.gemma4.loader import load_audio_model

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/gemma4'))
sys.path.insert(0,str(ROOT/'scripts/gemma4'))
from test_step5_1_vision_tower import metrics
from test_step4_1_ring_and_shared_kv import Guard
import test_step4_3_31b_vram_stress26 as memory_monitor
memory_monitor._infinilm = _infinilm
settled_smi = memory_monitor.settled_smi
from hf_common import cases,prepare,on_device
OUT=ROOT/'build/gemma4-step5.2'
MODEL='/data/models/gemma-4-E2B-it'


def save(name,x):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/(name+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def clean():
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()


def native_formula_checks():
    # Stress both subsampling channel counts and repeat to detect shared-memory races.
    for channels in [32,128]:
        nx=torch.randn(100000,channels,device='cuda',dtype=torch.bfloat16)*10
        nw=torch.randn(channels,device='cuda',dtype=torch.bfloat16)
        truth=torch.nn.functional.layer_norm(nx,(channels,),nw,eps=1e-6).relu()
        for repeat in range(3):
            ny=nx.clone();torch.cuda.synchronize()
            _infinilm.gemma4_audio_layernorm_relu(ny.data_ptr(),nw.data_ptr(),len(nx),channels,1e-6)
            torch.testing.assert_close(ny,truth,rtol=0,atol=0)
    for length in [50,63,75,100,750]:
        nx=torch.randn(1,1024,length,device='cuda',dtype=torch.bfloat16).transpose(1,2)
        nw=torch.randn(1024,device='cuda',dtype=torch.bfloat16)
        fp=nx.float()
        truth=(fp*torch.pow(fp.pow(2).mean(-1,keepdim=True)+1e-6,-.5)*nw.float()).bfloat16()
        inp=nx.contiguous();ny=torch.empty_like(inp);torch.cuda.synchronize()
        _infinilm.gemma4_audio_conv_rmsnorm(inp.data_ptr(),nw.data_ptr(),ny.data_ptr(),length,1024,1e-6)
        torch.testing.assert_close(ny,truth,rtol=0,atol=0)
    T,H,valid=24,1024,19
    x=torch.randn(T,H,device='cuda',dtype=torch.bfloat16)
    y=torch.empty_like(x)
    torch.cuda.synchronize()
    _infinilm.gemma4_audio_pointwise(x.data_ptr(),0,y.data_ptr(),T,H,0,1.,valid)
    torch.testing.assert_close(y,torch.nn.functional.silu(x),rtol=0,atol=0)
    gate=torch.randn(T,2*H,device='cuda',dtype=torch.bfloat16)
    torch.cuda.synchronize()
    _infinilm.gemma4_audio_pointwise(gate.data_ptr(),0,y.data_ptr(),T,H,1,1.,valid)
    torch.testing.assert_close(y,torch.nn.functional.glu(gate,-1),rtol=0,atol=0)
    w=torch.randn(H,1,5,device='cuda',dtype=torch.bfloat16)
    poisoned=x.clone();poisoned[valid:]=1000
    zeroed=x.clone();zeroed[valid:]=0
    expected=torch.nn.functional.conv1d(torch.nn.functional.pad(zeroed.T[None],(4,0)),w,groups=H)[0].T
    torch.cuda.synchronize()
    _infinilm.gemma4_audio_depthwise(poisoned.data_ptr(),w.data_ptr(),y.data_ptr(),T,H,5,valid)
    torch.testing.assert_close(y,expected,rtol=0,atol=0)
    # Large, poisoned tail values must be removed before a following operator.
    torch.cuda.synchronize()
    _infinilm.gemma4_audio_pointwise(poisoned.data_ptr(),0,y.data_ptr(),T,H,3,1e10,valid)
    torch.testing.assert_close(y,zeroed,rtol=0,atol=0)
    heads,chunk,left=2,12,13;C=24;P=13;blocks=2
    ac=torch.randn(1,heads,blocks,chunk,C,device='cuda')*8
    bd=torch.randn(1,heads,blocks,chunk,P,device='cuda')*8
    cfg=Gemma4Config.from_pretrained(MODEL,local_files_only=True).audio_config
    with torch.device('meta'):attention=hf.Gemma4AudioAttention(cfg,0)
    shifted=attention._rel_shift(bd)
    cap=torch.tensor(50.,device='cuda',dtype=torch.bfloat16)
    reference=torch.tanh((ac+shifted)/cap)*cap
    for block in range(blocks):
        for i in range(chunk):
            row=block*chunk+i
            for j in range(C):
                key=block*chunk-left+1+j
                if key<0 or key>=valid or row>=valid or row-key<0 or row-key>=left-1:
                    reference[:,:,block,i,j]=-1e9
    reference=reference.softmax(-1)
    actual=ac.clone();torch.cuda.synchronize()
    _infinilm.gemma4_audio_scores(actual.data_ptr(),bd.data_ptr(),T,heads,chunk,left,valid)
    torch.testing.assert_close(actual,reference,rtol=0,atol=0)
    return dict(strided_conv_rms_max_abs=0.,strided_conv_rms_lengths=[50,63,75,100,750],layernorm_relu_max_abs=0.,layernorm_test_rows=100000,layernorm_repeats=3,silu_max_abs=0.,glu_max_abs=0.,causal_depthwise_max_abs=0.,padding_poison_max_abs=0.,
                dynamic_relative_softcap_mask_softmax_max_abs=0.)


def frontend():
    ref=AutoProcessor.from_pretrained(MODEL,local_files_only=True).feature_extractor
    native=Gemma4AudioFrontend();rows=[]
    with safe_open('artifacts/gemma4_golden/E2B/golden_audio_frontend_E2B.safetensors',framework='pt') as golden:
        for c in cases()['audio'][:14]:
            wave=np.load(c['npy'],allow_pickle=False);a=native(wave)
            b=ref([wave],sampling_rate=16000,padding=False,pad_to_multiple_of=None,max_length=None,truncation=False,return_tensors='pt')
            x=torch.from_numpy(a['input_features']);mask=torch.from_numpy(a['input_features_mask'])
            for truth in [b['input_features'],golden.get_tensor(c['id']+'.input_features')]:
                assert torch.equal(x,truth),c['id']
            assert torch.equal(mask,b['input_features_mask']) and torch.equal(mask,golden.get_tensor(c['id']+'.input_features_mask'))
            assert torch.isfinite(x).all()
            rows.append(dict(case=c['id'],samples=len(wave),frames=x.shape[1],valid_frames=int(mask.sum()),max_abs=0.0))
            print('FRONTEND',json.dumps(rows[-1]),flush=True)
    assert len(rows)==14 and rows[0]['frames']==0
    save('frontend',dict(rows=rows,frame_length=320,hop_length=160,fft_length=512,mel_floor=.001,zero_error=True))
    print('STEP_5_2_FRONTEND_PASS',flush=True)


def formulas():
    records=[]
    for label in ['E2B','E4B','31B','26B-A4B']:
        path=f'/data/models/gemma-4-{label}-it/config.json'
        raw=json.loads(Path(path).read_text());cfg=Gemma4Config.from_pretrained(path,local_files_only=True)
        parsed=_infinilm.gemma4_parse_config(path)
        assert parsed['has_audio_tower']==(raw['audio_config'] is not None)
        if cfg.audio_config is None:
            assert parsed['audio_spec'] is None
            records.append(dict(model=label,has_audio_tower=False,matched_fields=0))
            continue
        with torch.device('meta'):meta=hf.Gemma4AudioModel(cfg.audio_config)
        for key,value in parsed['audio_spec'].items():assert value==getattr(meta.config,key),(label,key,value)
        normalized=json.loads(json.dumps(meta.config.to_dict()))
        for key,value in raw['audio_config'].items():assert normalized[key]==value,(label,key)
        records.append(dict(model=label,has_audio_tower=True,matched_fields=len(parsed['audio_spec']),fields=parsed['audio_spec'],raw_fields=len(raw['audio_config'])))
    cfg=Gemma4Config.from_pretrained(MODEL,local_files_only=True).audio_config
    cfg._attn_implementation='eager'
    att=hf.Gemma4AudioAttention(cfg,0);pos=hf.Gemma4AudioRelPositionalEncoding(cfg)
    assert (att.chunk_size,att.context_size,pos(torch.zeros(1,24,1024)).shape[1])==(12,24,13)
    mask=hf.create_bidirectional_mask(config=cfg,inputs_embeds=torch.zeros(1,24,1024),attention_mask=torch.ones(1,24,dtype=torch.bool),and_mask_function=hf.sliding_window_mask_function((12,0)))
    visibility={str(i):torch.where(mask[0,0,i]==0)[0].tolist() for i in [0,1,11,12,13,23]}
    assert visibility['11']==list(range(12)) and visibility['12']==list(range(1,13))
    # Establish the actual rel_shift mapping from individually numbered values.
    x=torch.arange(12*13).reshape(1,1,1,12,13).float();shift=att._rel_shift(x)
    for i in range(12):
        for j in range(i+1,min(i+13,24)):
            assert shift[0,0,0,i,j]==x[0,0,0,i,j-i]
    for length in [1,2,3,4,49,199,249,2999]:assert (length+3)//4==((length+1)//2+1)//2
    conv=hf.Gemma4AudioLightConv1d(cfg)
    assert conv.depthwise_conv1d.left_pad==4 and conv.depthwise_conv1d.groups==1024
    assert not conv.depthwise_conv1d.bias
    refproj=hf.Gemma4MultimodalEmbedder(cfg,type('Text',(),{'hidden_size':1536})())
    assert not refproj.embedding_pre_projection_norm.with_scale
    source={}
    for name in ['Gemma4AudioRelPositionalEncoding','Gemma4AudioAttention','Gemma4AudioSubSampleConvProjectionLayer','Gemma4AudioSubSampleConvProjection','Gemma4AudioFeedForward','Gemma4AudioCausalConv1d','Gemma4AudioLightConv1d','Gemma4AudioLayer','Gemma4AudioModel','Gemma4MultimodalEmbedder']:
        lines,start=inspect.getsourcelines(getattr(hf,name));source[name]=dict(file=inspect.getsourcefile(getattr(hf,name)),first_line=start,last_line=start+len(lines)-1)
    native_checks=native_formula_checks()
    result=dict(configs=records,source=source,visibility=visibility,native=native_checks,chunk_size=12,context_size=24,relative_positions=13,approved_differences=True,
                q_scale=att.q_scale,k_scale=att.k_scale,convolution_left_pad=4,subsample_kernel=[3,3],subsample_stride=[2,2],subsample_padding=[1,1],output_length_2999=750)
    save('formulas',result);print('STEP_5_2_FORMULAS_PASS',json.dumps(result),flush=True)


def reference():
    # Load the actual official BF16 model, including its BF16 nonpersistent
    # inv_timescales buffer. Do not replace it with a FP32 approximation.
    from transformers import Gemma4ForConditionalGeneration
    model=Gemma4ForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
        attn_implementation={'text_config':'eager','vision_config':'eager','audio_config':'eager'}).eval().to('cuda')
    assert model.model.audio_tower.rel_pos_enc.inv_timescales.dtype==torch.bfloat16
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True);packet={};rows=[]
    for case in cases()['audio'][14:]:
        batch=on_device(prepare(proc,case,'audio'),'cuda',torch.bfloat16)
        with torch.inference_mode():truth=model.model.get_audio_features(batch['input_features'],batch['input_features_mask'])
        ident=case['id'];mask=truth.attention_mask[0];L=int(mask.sum())
        for k,t in [('input',batch['input_features']),('mask',batch['input_features_mask']),('tower',truth.last_hidden_state),('features',truth.pooler_output)]:packet[ident+'.'+k]=t.cpu().contiguous()
        row=dict(case=ident,samples=case['samples'],frames=batch['input_features'].shape[1],valid_frames=int(batch['input_features_mask'].sum()),tokens=L)
        if ident=='A_E2E_01':
            with safe_open('artifacts/gemma4_golden/E2B/golden_micro_E2B.safetensors',framework='pt') as g:gold=g.get_tensor('audio_tower.last_hidden_state')
            row['golden']=metrics(truth.last_hidden_state,gold);assert row['golden']['max_abs']==0.0,row
        if ident=='A_LONG_30S':assert row['samples']==480000 and row['valid_frames']==2999 and L==750
        rows.append(row);print('REFERENCE',json.dumps(row),flush=True)
        del truth,batch;clean()
    save_file(packet,str(OUT/'reference.safetensors'));save('reference',dict(rows=rows,source='official from_pretrained eager BF16',tf32=False,frequency_dtype='bfloat16'))
    del model,proc,packet;clean();print('STEP_5_2_REFERENCE_PASS',flush=True)


def run_native(model,features,mask,guarded=True):
    T=features.shape[1];valid=int(mask.sum());L=(valid+3)//4
    inp=features.to('cuda',dtype=torch.float32).contiguous()
    out=torch.empty(L,1536,device='cuda',dtype=torch.bfloat16);tower=torch.empty_like(out)
    torch.cuda.synchronize();state=AudioPrefillState(model);guard=Guard() if guarded else None
    model.encode_call_count(reset=True)
    if guard:guard.begin()
    try:state.prefill(inp,out,valid_frames=valid,tower_out=tower.data_ptr())
    finally:copies=guard.end() if guard else {}
    assert model.encode_call_count()==1
    before=model.encode_call_count()
    for _ in range(8):assert state.decode_audio_embeddings().data_ptr()==out.data_ptr()
    delta=model.encode_call_count()-before;assert delta==0
    audit=model.audit();assert audit['weights']['cpu_tensors']==0 and audit['pool']['in_use_bytes']==0
    if guard:assert copies['d2h_bytes']==0,copies
    return out,tower,dict(frames=T,valid_frames=valid,tokens=L,copies=copies,audit=audit,prefill_calls=before,decode_steps=8,decode_call_delta=delta)


def real():
    model,residency=load_audio_model(MODEL)
    assert residency['checkpoint_ledger']==dict(raw=2011,text=540,vision=659,audio=752,skipped_shared=60)
    assert residency['device_clipping_scalars']==480
    rows=[]
    with safe_open(str(OUT/'reference.safetensors'),framework='pt') as ref:
        # Warm every production shape before defining the resident-weight/SDK
        # baseline, including the largest 30-second input.
        for case in cases()['audio'][14:]:
            out,tower,_=run_native(model,ref.get_tensor(case['id']+'.input'),ref.get_tensor(case['id']+'.mask'),False)
            # The diagnostics also initialize Torch's dtype-conversion GPU
            # modules. Include that one-time runtime footprint in the baseline.
            metrics(out,ref.get_tensor(case['id']+'.features')[0,:len(out)])
            metrics(tower,ref.get_tensor(case['id']+'.tower')[0,:len(tower)])
            del out,tower;clean();model.trim_memory()
        baseline=settled_smi();print('AUDIO_STATIC_BASELINE',baseline['used_mib'],baseline['sdk']['free_bytes'],flush=True)
        for case in cases()['audio'][14:]:
            ident=case['id'];out,tower,audit=run_native(model,ref.get_tensor(ident+'.input'),ref.get_tensor(ident+'.mask'))
            L=len(out);m=metrics(out,ref.get_tensor(ident+'.features')[0,:L]);t=metrics(tower,ref.get_tensor(ident+'.tower')[0,:L])
            row=dict(case=ident,samples=case['samples'],features=m,tower=t,**audit)
            if ident=='A_E2E_01':
                with safe_open('artifacts/gemma4_golden/E2B/golden_micro_E2B.safetensors',framework='pt') as g:row['golden']=metrics(tower,g.get_tensor('audio_tower.last_hidden_state')[0])
            rows.append(row);save('real-attempt',dict(rows=rows));print('AUDIO_NATIVE',json.dumps(row),flush=True)
            if 'golden' in row:assert row['golden']['cos_sim']>.9999,row
            # As in Step 5.1, gate each entire feature matrix and report
            # per-token minima separately instead of changing the metric.
            assert min(m['cos_sim'],t['cos_sim'])>.9999,row
            if ident=='A_LONG_30S':assert L==750
            del out,tower;clean();trim=model.trim_memory();assert trim['cached_free_bytes']==0
            after=settled_smi(baseline);row['after_trim']=after
            assert abs(after['used_mib']-baseline['used_mib'])<=2,(baseline,after)
            assert abs(after['sdk']['free_bytes']-baseline['sdk']['free_bytes'])<=2*1024**2
    save('real',dict(rows=rows,residency=residency,baseline=baseline,decode_simulated=True))
    del model;clean();print('STEP_5_2_REAL_PASS',flush=True)


def rejection():
    # Initialize the exact device token-check path before measuring persistent
    # allocations; driver module code remains resident until process exit.
    warm_path='/data/models/gemma-4-31B-it/config.json'
    warm_model=_infinilm.Gemma4ForCausalLM(warm_path,16,True)
    warm_ids=torch.tensor([[2,258881,3]],device='cuda',dtype=torch.int64)
    warm_features=torch.zeros(1,1,128,device='cuda')
    torch.cuda.synchronize()
    try:warm_model.forward_audio_request(warm_ids.data_ptr(),3)
    except ValueError as e:assert '[Gemma4Audio]' in str(e) and 'metadata-only' not in str(e)
    else:raise AssertionError('warm rejection did not throw')
    del warm_model,warm_ids,warm_features;clean()
    results=[];before=settled_smi()
    def expect(label,action):
        try:action()
        except ValueError as e:
            assert '[Gemma4Audio]' in str(e) and 'metadata-only' not in str(e),str(e)
            results.append(dict(case=label,error=str(e),status='PASS'));return
        raise AssertionError('audio request was not rejected: '+label)
    for label in ['31B','26B-A4B']:
        path=f'/data/models/gemma-4-{label}-it/config.json'
        expect(label+'_python_payload',lambda:validate_audio_request(path,audio_payload=np.zeros((1,128),np.float32)))
        expect(label+'_python_token',lambda:validate_audio_request(path,input_ids=[2,258881,3]))
        expect(label+'_python_loader',lambda:load_audio_model(Path(path).parent))
        expect(label+'_native_constructor',lambda:_infinilm.Gemma4AudioEncoder(path))
        # Real configs are kept intact. Metadata-only construction skips all
        # text weights/KV allocation; rejection runs before unsupported MoE
        # inference or any decoder execution, including the real forward API.
        model=_infinilm.Gemma4ForCausalLM(path,16,True)
        features=torch.zeros(1,1,128,device='cuda');ids=torch.tensor([[2,258881,3]],device='cuda',dtype=torch.int64)
        torch.cuda.synchronize()
        expect(label+'_native_forward_token',lambda:model.forward_logits_at_last_token([2,258881,3]))
        expect(label+'_native_forward_features',lambda:model.forward_logits_at_last_token([2],audio_features=features.data_ptr()))
        expect(label+'_native_generate_token',lambda:model.generate([2,258881,3],1))
        expect(label+'_native_generate_features',lambda:model.generate([2],1,audio_features=features.data_ptr()))
        expect(label+'_native_engine_token',lambda:model.forward_audio_request(ids.data_ptr(),3))
        expect(label+'_native_engine_features',lambda:model.forward_audio_request(ids.data_ptr(),3,features.data_ptr()))
        del model,features,ids;clean()
    after=settled_smi(before);assert abs(after['used_mib']-before['used_mib'])<=2
    save('rejection',dict(rows=results,before=before,after=after));print('STEP_5_2_REJECTION_PASS',len(results),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('--mode',choices=['formulas','frontend','reference','real','rejection'],required=True);args=args.parse_args()
    torch.set_num_threads(8);torch.manual_seed(20260404)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True,exist_ok=True)
    globals()[args.mode]()
