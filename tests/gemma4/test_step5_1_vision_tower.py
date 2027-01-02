"""Independent native vision/HF eager comparisons and real physical occupancy."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse
import gc
import inspect
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoProcessor, Gemma4Config
from transformers.models.gemma4 import modeling_gemma4 as hf
import _infinilm
from infinilm.models.gemma4.loader import load_vision_model

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gemma4'))
sys.path.insert(0,str(ROOT/'tests/gemma4'))
from hf_common import cases,prepare
from test_step4_1_ring_and_shared_kv import Guard
OUT=ROOT/'build/gemma4-step5.1'
MIB=1024**2
DTYPE=torch.bfloat16

def clean():
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()

def save(name,x):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def metrics(x,y):
    assert x.shape==y.shape,(x.shape,y.shape)
    a=x.detach().double().cpu();b=y.detach().double().cpu()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(shape=list(a.shape),cos_sim=float(F.cosine_similarity(a.flatten(),b.flatten(),dim=0)),
                min_token_cos=float(F.cosine_similarity(a,b,dim=-1).min()),max_abs=float((a-b).abs().max()))

class Reference(torch.nn.Module):
    # Execute the installed official get_image_features method unchanged.
    get_image_features=hf.Gemma4Model.get_image_features
    def __init__(self,config,tensors):
        super().__init__();self.config=config
        config.vision_config._attn_implementation="eager"
        self.vision_tower=hf.Gemma4VisionModel(config.vision_config)
        self.embed_vision=hf.Gemma4MultimodalEmbedder(config.vision_config,config.text_config)
        state={k.removeprefix('model.'):v for k,v in tensors.items()}
        self.load_state_dict(state,strict=True)
        self.to(device='cuda',dtype=DTYPE).eval()
        assert self.vision_tower.config._attn_implementation=='eager'
        # from_pretrained(dtype=BF16) creates the explicit-float rotary buffers
        # in FP32. Module.to(dtype) would incorrectly cast these to BF16.
        rope=self.vision_tower.encoder.rotary_emb
        inv,rope.attention_scaling=rope.compute_axial_rope_parameters(config.vision_config)
        rope.inv_freq=inv.to('cuda');rope.original_inv_freq=rope.inv_freq.clone()
        assert rope.inv_freq.dtype==torch.float32

def checkpoint_tensors(model_dir):
    with safe_open(str(Path(model_dir)/'model.safetensors'),framework='pt',device='cpu') as f:
        return {k:f.get_tensor(k) for k in f.keys() if k.startswith(('model.vision_tower.','model.embed_vision.'))}

def native_call(model,pixels,positions,H,guard=True):
    # Metadata describes a complete rectangular grid. Pixels/positions only
    # move host->device at the API boundary, never back during native encode.
    assert pixels.device.type=='cpu' and positions.device.type=='cpu'
    valid=(positions>=0).all(-1)
    width=int(positions[valid,0].max())+1;height=int(positions[valid,1].max())+1
    N=len(pixels);p=pixels.to(device='cuda',dtype=torch.float32).contiguous()
    ids=positions.to(device='cuda',dtype=torch.int32).contiguous()
    L=width*height//9
    out=torch.empty((L,H),device='cuda',dtype=DTYPE)
    tower=torch.empty((L,model.expected_weights()['model.vision_tower.patch_embedder.input_proj.weight'][0]),device='cuda',dtype=DTYPE)
    torch.cuda.synchronize()
    g=Guard() if guard else None
    if g:g.begin()
    try:model.encode(p.data_ptr(),ids.data_ptr(),out.data_ptr(),N,width,height,0,tower.data_ptr())
    finally:copy=g.end() if g else {}
    if g:
        assert copy['d2h_bytes']==0,copy
    audit=model.audit();assert audit['pool']['in_use_bytes']==0
    assert audit['weights']['cpu_tensors']==0 and audit['peak_total_attention_workspace_bytes']<150*MIB
    model.trim_memory();assert model.audit()['pool']['cached_free_bytes']==0
    return out,tower,dict(patches=N,valid_patches=width*height,width=width,height=height,copy_guard=copy,audit=audit)

def native_formula_checks():
    report={}
    for D in [64,72,768,1152]:
        x=torch.randn(64,D,device='cuda',dtype=DTYPE);w=torch.randn(D,device='cuda',dtype=DTYPE)
        for weighted in [False,True]:
            y=torch.empty_like(x)
            truth=x.float()*(x.float().square().mean(-1,keepdim=True)+1e-6).pow(-.5)
            if weighted:truth=truth*w.float()
            truth=truth.to(DTYPE);torch.cuda.synchronize()
            _infinilm.gemma4_vision_norm(x.data_ptr(),w.data_ptr() if weighted else 0,y.data_ptr(),64,D,1e-6)
            torch.testing.assert_close(y,truth,rtol=0,atol=0)
        report['norm_'+str(D)]=dict(weighted_max_abs=0.,unweighted_max_abs=0.)
    table=torch.arange(64,device='cuda',dtype=torch.float32).reshape(2,8,4).to(DTYPE)
    pos=torch.tensor([[1,2],[-1,-1],[2,1]],device='cuda',dtype=torch.int32)
    x=torch.ones(3,4,device='cuda',dtype=DTYPE);truth=x.clone()
    truth[0]+=table[0,1]+table[1,2];truth[1]=0;truth[2]+=table[0,2]+table[1,1]
    torch.cuda.synchronize();_infinilm.gemma4_vision_position(x.data_ptr(),table.data_ptr(),pos.data_ptr(),3,4,8)
    torch.testing.assert_close(x,truth,rtol=0,atol=0);report['position_padding']=True
    pos=torch.stack(torch.meshgrid(torch.arange(3),torch.arange(3),indexing='xy'),-1).reshape(9,2).int().to('cuda');pos[-1]=-1
    scores=torch.ones(9,9,device='cuda',dtype=torch.float32);torch.cuda.synchronize()
    _infinilm.gemma4_vision_softmax(scores.data_ptr(),pos.data_ptr(),1,9)
    probs=scores.view(DTYPE).reshape(9,18)[:,:9]
    truth=torch.zeros_like(probs);truth[:8,:8]=.125
    torch.testing.assert_close(probs,truth,rtol=0,atol=0)
    pos.fill_(-1);scores.fill_(1);torch.cuda.synchronize()
    _infinilm.gemma4_vision_softmax(scores.data_ptr(),pos.data_ptr(),1,9)
    assert probs.eq(0).all() and torch.isfinite(probs).all();report['bidirectional_padding_and_all_masked']=True
    pos=torch.stack(torch.meshgrid(torch.arange(6),torch.arange(6),indexing='xy'),-1).reshape(36,2).int().to('cuda')
    x=torch.arange(144,device='cuda',dtype=torch.float32).reshape(36,4).to(DTYPE)
    perm=torch.randperm(36,device='cuda');x=x[perm].contiguous();pos=pos[perm].contiguous()
    index=torch.empty(36,device='cuda',dtype=torch.int32);pooled=torch.empty(4,4,device='cuda',dtype=torch.float32)
    cells=pos[:,0]//3+2*(pos[:,1]//3)
    expected=torch.stack([x[cells==i].float().div(9).sum(0).to(DTYPE).float()*2 for i in range(4)])
    torch.cuda.synchronize();_infinilm.gemma4_vision_pool(x.data_ptr(),pos.data_ptr(),index.data_ptr(),pooled.data_ptr(),36,6,4,4,3)
    torch.testing.assert_close(pooled,expected,rtol=0,atol=0)
    bias=torch.tensor([1,2,3,4],device='cuda',dtype=DTYPE);scale=torch.tensor([.3,.5,.75,1.],device='cuda',dtype=DTYPE)
    y=torch.empty(4,4,device='cuda',dtype=DTYPE);expected=((pooled-bias.float())*scale.float()).to(DTYPE)
    torch.cuda.synchronize();_infinilm.gemma4_vision_standardize(pooled.data_ptr(),bias.data_ptr(),scale.data_ptr(),y.data_ptr(),4,4)
    torch.testing.assert_close(y,expected,rtol=0,atol=0);report['pool_shuffled_2d_and_standardize']=True
    return report

def formulas():
    records=[]
    for label in ['E2B','E4B','31B','26B-A4B']:
        path=f'/data/models/gemma-4-{label}-it/config.json'
        config=Gemma4Config.from_pretrained(path,local_files_only=True)
        native=_infinilm.gemma4_parse_config(path)['vision_spec']
        with torch.device('meta'):meta=hf.Gemma4VisionModel(config.vision_config)
        for key,value in native.items():
            assert value==getattr(meta.config,key),(label,key,value,getattr(meta.config,key))
        records.append(dict(model=label,fields=native,matched_fields=len(native)))
    # Distinct x/y position table entries establish axis order and padding.
    from types import SimpleNamespace
    tiny=SimpleNamespace(hidden_size=4,patch_size=1,position_embedding_size=8)
    patch=hf.Gemma4VisionPatchEmbedder(tiny)
    with torch.no_grad():patch.position_embedding_table.copy_(torch.arange(64).reshape(2,8,4))
    pos=torch.tensor([[[1,2],[-1,-1],[2,1]]]);mask=(pos<0).any(-1)
    result=patch._position_embeddings(pos,mask)
    assert torch.equal(result[0,0],patch.position_embedding_table[0,1]+patch.position_embedding_table[1,2])
    assert result[0,1].eq(0).all()
    rotary=[]
    for D in [64,72]:
        vc=SimpleNamespace(head_dim=D,hidden_size=D*2,num_attention_heads=2,rope_parameters={'rope_type':'axial','rope_theta':100.})
        rope=hf.Gemma4VisionRotaryEmbedding(vc).to('cuda')
        T=4096
        xy=torch.stack((torch.arange(T),torch.arange(T).flip(0)),-1).unsqueeze(0).to('cuda',dtype=torch.int32)
        xy[0,-1]=-1
        x=torch.randn(1,T,2,D,device='cuda',dtype=DTYPE);y=torch.empty_like(x)
        c,s=rope(x,xy)
        expected=hf.apply_multidimensional_rope(x,c,s,xy)
        _infinilm.gemma4_vision_rope(x.data_ptr(),y.data_ptr(),xy.data_ptr(),T,2,D,100.)
        torch.testing.assert_close(y,expected,rtol=0,atol=0)
        assert torch.equal(rope.inv_freq.cpu(),1/(100.**(torch.arange(0,D//2,2,dtype=torch.float)/(D//2))))
        rotary.append(dict(head_dim=D,axis_width=D//2,half_pair_offset=D//4,positions=T,max_abs=0.))
    cfg=SimpleNamespace(hidden_size=4,use_clipped_linears=True)
    clip=hf.Gemma4ClippableLinear(cfg,4,4).to(dtype=DTYPE)
    with torch.no_grad():clip.linear.weight.copy_(torch.eye(4));clip.input_min.fill_(-1);clip.input_max.fill_(1);clip.output_min.fill_(-.5);clip.output_max.fill_(.75)
    v=torch.tensor([[-2.,-.3,.5,2.]],dtype=DTYPE)
    torch.testing.assert_close(clip(v),v.clamp(-1,1).clamp(-.5,.75),rtol=0,atol=0)
    pool=hf.Gemma4VisionPooler(SimpleNamespace(hidden_size=4))
    xy=torch.stack(torch.meshgrid(torch.arange(6),torch.arange(6),indexing='xy'),-1).reshape(1,36,2)
    values=torch.arange(144).reshape(1,36,4).to(DTYPE)
    got,mask=pool(values,xy,torch.zeros(1,36,dtype=torch.bool),4)
    manual=torch.stack([values[0,((xy[0,:,0]//3)+(xy[0,:,1]//3)*2)==j].float().div(9).sum(0).to(DTYPE).float()*2 for j in range(4)]).unsqueeze(0)
    torch.testing.assert_close(got,manual,rtol=0,atol=0)
    # Pool outputs FP32; standardization precedes BF16 rounding and a
    # parameter-free FP32 RMSNorm then the projection.
    vc=SimpleNamespace(hidden_size=4,rms_norm_eps=1e-6)
    projector=hf.Gemma4MultimodalEmbedder(vc,SimpleNamespace(hidden_size=3)).to(dtype=DTYPE)
    bias=torch.tensor([1,2,3,4],dtype=DTYPE);scale=torch.tensor([.3,.5,.75,1.],dtype=DTYPE)
    z=((got-bias.float())*scale.float()).to(DTYPE)
    norm=(z.float()*(z.float().square().mean(-1,keepdim=True)+1e-6).pow(-.5)).to(DTYPE)
    torch.testing.assert_close(projector(z),F.linear(norm,projector.embedding_projection.weight),rtol=0,atol=0)
    source={}
    for name in ['Gemma4VisionPatchEmbedder','Gemma4VisionPooler','Gemma4VisionRotaryEmbedding','apply_multidimensional_rope','Gemma4VisionAttention','Gemma4VisionEncoderLayer','Gemma4ClippableLinear','Gemma4RMSNorm','Gemma4VisionModel','Gemma4MultimodalEmbedder']:
        lines,start=inspect.getsourcelines(getattr(hf,name));source[name]=dict(file=inspect.getsourcefile(getattr(hf,name)),first_line=start,last_line=start+len(lines)-1)
    result=dict(configs=records,rotary=rotary,position=True,pooling=True,clipping=True,standardize=True,projector=True,source=source,native=native_formula_checks(),
                shape_correction=dict(approved=True,original_patches=4480,official_patches=10080,pooling_kernel=3,query_chunk=512,head_group=1,pv_query_padding=1024,group_order_correction_approved=True))
    save('formulas.json',result);print('VISION_FORMULAS_PASS',json.dumps(result),flush=True)

def real_reference():
    # Official and native BLAS execution are isolated: alternating their
    # handles in one MACA process reproducibly faults at the next native QK.
    # Save complete tensors, not Top-k or summary metrics.
    from safetensors.torch import save_file
    path='/data/models/gemma-4-E2B-it'
    config=Gemma4Config.from_pretrained(path,local_files_only=True)
    tensors=checkpoint_tensors(path);ref=Reference(config,tensors)
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    packet={};seen=set();index=0
    for case in cases()['vision']:
        batch=prepare(processor,case,'vision')
        for j,image in enumerate(case['images']):
            key=(image,case['max_soft_tokens'],json.dumps(case.get('preprocess',{}),sort_keys=True))
            if key in seen:continue
            seen.add(key)
            pixels=batch['pixel_values'][j].to(DTYPE).float().contiguous()
            pos=batch['image_position_ids'][j].contiguous()
            with torch.inference_mode():
                expected=ref.get_image_features(pixels.unsqueeze(0).to('cuda',dtype=DTYPE),pos.unsqueeze(0).to('cuda'))
                torch.cuda.synchronize()
                packet[f'{index}.features']=expected.pooler_output[0].detach().cpu().contiguous()
                packet[f'{index}.tower']=expected.last_hidden_state.detach().cpu().contiguous()
            packet[f'{index}.pixels']=pixels
            packet[f'{index}.positions']=pos
            index+=1
            print('REAL_REFERENCE',case['id'],j,index,flush=True)
            del expected
    OUT.mkdir(parents=True,exist_ok=True)
    save_file(packet,str(OUT/'real-reference.safetensors'))
    print('STEP_5_1_REAL_REFERENCE_PASS',index,flush=True)


def real_precision(limit=0):
    # This subprocess genuinely recomputes the official reference every run.
    # A stale archive or a subset of vocabulary/features cannot substitute.
    with (OUT/'real-reference.log').open('w') as log:
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--mode','real_reference'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    # Initialize this process's native interoperability context only after
    # the official worker has exited; no overlapping active GPU contexts.
    warm=torch.ones(16,16,device='cuda',dtype=DTYPE)
    warm=warm@warm;torch.cuda.synchronize();del warm;clean()
    path='/data/models/gemma-4-E2B-it';config=Gemma4Config.from_pretrained(path,local_files_only=True)
    native,residency=load_vision_model(path)
    scalars={k:v for k,v in native.expected_weights().items() if k.endswith(('input_min','input_max','output_min','output_max'))}
    assert len(scalars)==448 and all(v==[1] for v in scalars.values())
    residency['device_clipping_scalars']=len(scalars)
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    rows=[];seen=set();index=0
    with safe_open(str(OUT/'real-reference.safetensors'),framework='pt',device='cpu') as packet:
        for case in cases()['vision']:
            batch=prepare(processor,case,'vision')
            for j,image in enumerate(case['images']):
                key=(image,case['max_soft_tokens'],json.dumps(case.get('preprocess',{}),sort_keys=True))
                if key in seen:continue
                seen.add(key)
                pixels=batch['pixel_values'][j].to(DTYPE).float().contiguous();pos=batch['image_position_ids'][j]
                # Match every actual processor input before trusting this
                # independently computed complete official feature tensor.
                assert torch.equal(pixels,packet.get_tensor(f'{index}.pixels'))
                assert torch.equal(pos,packet.get_tensor(f'{index}.positions'))
                expected_features=packet.get_tensor(f'{index}.features')
                expected_tower=packet.get_tensor(f'{index}.tower')
                with torch.inference_mode():
                    out,tower,audit=native_call(native,pixels,pos,config.text_config.hidden_size)
                    m=metrics(out,expected_features);t=metrics(tower,expected_tower)
                    row=dict(case=case['id'],image=image,budget=case['max_soft_tokens'],features=m,tower=t,
                             reference_process_isolated=True,**audit)
                    rows.append(row);save('real-attempt.json',rows);print('REAL_VISION',json.dumps(row),flush=True)
                    assert m['cos_sim']>.9999 and t['cos_sim']>.9999,row
                    if case['id']=='V01':
                        with safe_open('artifacts/gemma4_golden/E2B/golden_micro_E2B.safetensors',framework='pt') as f:g=f.get_tensor('vision_tower.last_hidden_state')
                        golden=metrics(tower,g);assert golden['min_token_cos']>.9999,golden
                        row['golden']=golden
                index+=1;del out,tower,expected_features,expected_tower
                if limit and len(rows)>=limit:break
            if limit and len(rows)>=limit:break
        if not limit:
            assert len(packet.keys())==4*len(rows)
    save('real.json',dict(rows=rows,residency=residency,unique_cases=len(rows)))
    del native,processor;clean()
    print('REAL_VISION_PASS',len(rows),flush=True)


def synthetic_tensors(config,expected):
    gen=torch.Generator().manual_seed(20261229)
    data={}
    for name,shape in sorted(expected.items()):
        t=torch.randn(shape,generator=gen)*.02
        if name.endswith('norm.weight'):
            t+=1.
            # Deterministic nonzero, variance-controlled weights. With official
            # attention scaling=1, learnable Q/K gains supply 1/sqrt(D).
            # Residual branch gains use the standard 1/sqrt(2*depth) scaling.
            if name.endswith(('self_attn.q_norm.weight','self_attn.k_norm.weight')):
                t*=config.vision_config.head_dim**-.25
            elif name.endswith(('post_attention_layernorm.weight','post_feedforward_layernorm.weight')):
                t*=(2*config.vision_config.num_hidden_layers)**-.5
        if name.endswith('std_scale'):t+=.9
        if name.endswith('std_bias'):t*=15.
        data[name]=t.to(DTYPE)
    return data

def synthetic_weight_digest(tensors):
    import ctypes
    import hashlib
    result=hashlib.sha256()
    for name,tensor in sorted(tensors.items()):
        result.update(name.encode());result.update(str(tuple(tensor.shape)).encode())
        result.update(ctypes.string_at(tensor.data_ptr(),tensor.numel()*tensor.element_size()))
    return result.hexdigest()


def synthetic_reference():
    from safetensors.torch import save_file
    path='/data/models/gemma-4-31B-it';config=Gemma4Config.from_pretrained(path,local_files_only=True)
    config.vision_config._attn_implementation='eager'
    with torch.device('meta'):
        tower=hf.Gemma4VisionModel(config.vision_config)
        projector=hf.Gemma4MultimodalEmbedder(config.vision_config,config.text_config)
    shapes={'model.vision_tower.'+k:list(v.shape) for k,v in tower.state_dict().items()}
    shapes.update({'model.embed_vision.'+k:list(v.shape) for k,v in projector.state_dict().items()})
    del tower,projector
    tensors=synthetic_tensors(config,shapes)
    digest=synthetic_weight_digest(tensors)
    ref=Reference(config,tensors);del tensors
    processor=AutoProcessor.from_pretrained('/data/models/gemma-4-E2B-it',local_files_only=True)
    packet={};rows=[]
    for idx in [0,1,13]:
        for budget in [70,140,280,560,1120]:
            case=dict(cases()['vision'][idx]);case['max_soft_tokens']=budget;case['images']=[case['images'][0]]
            batch=prepare(processor,case,'vision');pixels=batch['pixel_values'][0].to(DTYPE).float();pos=batch['image_position_ids'][0]
            ident=f"{case['id']}_{budget}"
            with torch.inference_mode():
                expected=ref.get_image_features(pixels.unsqueeze(0).to('cuda',dtype=DTYPE),pos.unsqueeze(0).to('cuda'))
            packet[ident+'.pixels']=pixels.contiguous();packet[ident+'.positions']=pos.int().contiguous()
            packet[ident+'.features']=expected.pooler_output[0].cpu().contiguous()
            packet[ident+'.tower']=expected.last_hidden_state.cpu().contiguous()
            assert torch.isfinite(packet[ident+'.features']).all()
            rows.append(dict(id=ident,case=case['id'],budget=budget))
            del expected,batch;clean();print('SYNTHETIC_REFERENCE_CASE_PASS',ident,flush=True)
    # The approved 4480-patch check exercises attention without invalid /9 pooling.
    gen=torch.Generator().manual_seed(20261230)
    N=4480;Q=config.vision_config.num_attention_heads;D=config.vision_config.head_dim
    for name in ['q','k','v']:
        x=torch.randn(N,Q,D,generator=gen).to(DTYPE)
        if name!='v':x=(x.float()*.1).to(DTYPE)
        packet['attention_4480.'+name]=x.contiguous()
    with torch.inference_mode():
        q,k,v=[packet['attention_4480.'+n].to('cuda') for n in ['q','k','v']]
        scores=torch.matmul(q.transpose(0,1),k.transpose(0,1).transpose(-1,-2))
        expected=torch.matmul(scores.float().softmax(-1).to(DTYPE),v.transpose(0,1)).transpose(0,1)
        packet['attention_4480.expected']=expected.cpu().contiguous()
    save_file(packet,str(OUT/'synthetic_reference.safetensors'))
    save('synthetic_reference.json',dict(rows=rows,weight_sha256=digest,seed=20261229,
        source='installed unmodified HF get_image_features eager BF16',process_isolation=True,
        initialization=dict(linear_std=.02,qk_norm_gain=D**-.25,residual_norm_gain=(2*config.vision_config.num_hidden_layers)**-.5)))
    del ref,processor,packet,q,k,v,scores,expected;clean()
    print('STEP_5_1_SYNTHETIC_REFERENCE_PASS',flush=True)


def synthetic_precision(limit=0):
    path='/data/models/gemma-4-31B-it';config=Gemma4Config.from_pretrained(path,local_files_only=True)
    manifest=json.loads((OUT/'synthetic_reference.json').read_text())
    native=_infinilm.Gemma4VisionEncoder(path+'/config.json');tensors=synthetic_tensors(config,native.expected_weights());del native
    digest=synthetic_weight_digest(tensors);assert digest==manifest['weight_sha256']
    native,residency=load_vision_model(path,tensors);del tensors
    rows=[]
    with safe_open(str(OUT/'synthetic_reference.safetensors'),framework='pt',device='cpu') as packet:
        for case in manifest['rows'][:limit or None]:
            ident=case['id'];pixels=packet.get_tensor(ident+'.pixels');pos=packet.get_tensor(ident+'.positions')
            with torch.inference_mode():out,tower,audit=native_call(native,pixels,pos,config.text_config.hidden_size)
            m=metrics(out,packet.get_tensor(ident+'.features'));t=metrics(tower,packet.get_tensor(ident+'.tower'))
            row=dict(case=case['case'],budget=case['budget'],features=m,tower=t,**audit);rows.append(row)
            save('synthetic-attempt.json',rows);print('SYNTHETIC_VISION',json.dumps(row),flush=True)
            assert m['cos_sim']>.9999 and t['cos_sim']>.9999,row
            del out,tower;clean()
        q,k,v=[packet.get_tensor('attention_4480.'+n).to('cuda') for n in ['q','k','v']]
        N=4480;pos=torch.stack((torch.arange(N)%70,torch.arange(N)//70),-1).int().to('cuda');out=torch.empty_like(q)
        torch.cuda.synchronize()
        guard=Guard();guard.begin()
        try:native.attention_probe(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),pos.data_ptr(),N)
        finally:copies=guard.end()
        assert copies['d2h_bytes']==0,copies
        attention=metrics(out,packet.get_tensor('attention_4480.expected'));assert attention['min_token_cos']>.9999,attention
    save('synthetic.json',dict(rows=rows,residency=residency,attention_4480=attention,attention_copy_guard=copies,
        pretrained_weights=False,seed=20261229,weight_sha256=digest,reference=manifest,execution_sync_debug=os.environ.get('GEMMA4_SYNC_DEBUG','0')))
    del native,q,k,v,pos,out;clean();print('SYNTHETIC_VISION_PASS',len(rows),flush=True)


def physical_pressure():
    import test_step4_3_31b_vram_stress26 as memory
    memory._infinilm=_infinilm
    path='/data/models/gemma-4-31B-it';config=Gemma4Config.from_pretrained(path,local_files_only=True)
    native=_infinilm.Gemma4VisionEncoder(path+'/config.json');tensors=synthetic_tensors(config,native.expected_weights());del native
    native,residency=load_vision_model(path,tensors);del tensors;clean()
    weight_bytes=residency['weights']['device_bytes']
    processor=AutoProcessor.from_pretrained('/data/models/gemma-4-E2B-it',local_files_only=True)
    case=cases()['vision'][14]
    batch=prepare(processor,case,'vision');pixels=batch['pixel_values'][0].to(DTYPE).float();pos=batch['image_position_ids'][0]
    assert len(pixels)==10080
    warm=[]
    # Initialize the SDK/PyTorch kernel modules at the exact maximum shape
    # before defining a static baseline. A second encode verifies stable release.
    for i in range(6):
        with torch.inference_mode():out,tower,_=native_call(native,pixels,pos,config.text_config.hidden_size)
        assert torch.isfinite(out).all()
        del out,tower;clean();native.trim_memory();warm.append(memory.settled_smi())
        save('pressure-warm-attempt.json',warm)
        print('WARMUP_MEMORY',i,warm[-1]['used_mib'],warm[-1]['sdk']['free_bytes'],flush=True)
        if len(warm)>=2 and abs(warm[-1]['used_mib']-warm[-2]['used_mib'])<=2 and abs(warm[-1]['sdk']['free_bytes']-warm[-2]['sdk']['free_bytes'])<=2*MIB:break
    assert abs(warm[-1]['used_mib']-warm[-2]['used_mib'])<=2
    assert abs(warm[-1]['sdk']['free_bytes']-warm[-2]['sdk']['free_bytes'])<=2*MIB
    # Full static equivalent already includes these resident vision weights.
    # Subtract their exact payload from the dummy static allocation.
    payload=62546173024
    harness=_infinilm.Gemma4MemoryHarness(path+'/config.json',payload-weight_bytes,16)
    harness.model.trim_memory(True)
    # Establish 60996 MiB of static occupancy before requesting real KV.
    static=memory.settled_smi();gap=60996-static['used_mib']
    assert gap>=0,(static['used_mib'],weight_bytes)
    harness.reserve_static_guard(gap*MIB)
    static=memory.settled_smi();assert abs(static['used_mib']-60996)<=2,static
    harness.model.reset_cache(2048)
    baseline=memory.settled_smi()
    samples=[];stop=threading.Event()
    def sample():
        while not stop.is_set():
            samples.append(memory.smi());stop.wait(.2)
    thread=threading.Thread(target=sample);thread.start()
    try:
        with torch.inference_mode():out,tower,audit=native_call(native,pixels,pos,config.text_config.hidden_size)
        assert torch.isfinite(out).all()
    finally:stop.set();thread.join()
    del out,tower,batch;clean();native.trim_memory()
    after=memory.settled_smi(baseline)
    peak=max(x['used_mib'] for x in samples);assert peak<65260,peak
    blocked=sum('BLOCKED' in x['raw'].upper() for x in samples);assert blocked==0,samples
    assert audit['audit']['peak_total_attention_workspace_bytes']<150*MIB
    result=dict(static=static,baseline=baseline,after=after,peak_used_mib=peak,samples=samples,
                warmup=warm,static_payload_bytes=payload,vision_weight_bytes=weight_bytes,placeholder_bytes=payload-weight_bytes,
                guard_mib=gap,capacity=2048,pretrained_weights=False,blocked=blocked,oom=0,**audit)
    save('pressure.json',result);print('VISION_PHYSICAL_PASS',json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
    del native,harness,processor;clean()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['formulas','real','real_reference','synthetic_reference','synthetic','pressure','all'],default='all');parser.add_argument('--limit',type=int,default=0);args=parser.parse_args()
    torch.manual_seed(20261229);torch.set_num_threads(8)
    if args.mode=='all':
        for mode in ['formulas','real','synthetic_reference','synthetic','pressure']:
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--mode',mode,'--limit',str(args.limit)],check=True)
        print('STEP_5_1_ALL_PASS',flush=True)
        raise SystemExit(0)
    # The real mode must launch its official worker before initializing a GPU
    # context in this parent. All other modes use the original warmup here.
    if args.mode!='real':
        torch.cuda.init()
        warm=torch.ones(16,16,device='cuda',dtype=DTYPE)
        warm=warm@warm
        torch.cuda.synchronize()
        del warm
        clean()
    if args.mode in ['formulas','all']:formulas()
    if args.mode=='real_reference':real_reference()
    if args.mode in ['real','all']:real_precision(args.limit)
    if args.mode in ['synthetic_reference','all']:synthetic_reference()
    if args.mode in ['synthetic','all']:synthetic_precision(args.limit)
    if args.mode in ['pressure','all']:physical_pressure()
    print('STEP_5_1_'+args.mode.upper()+'_PASS',flush=True)
