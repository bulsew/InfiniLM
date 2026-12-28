"""Official HF inference, short-sequence hooks and deterministic greedy suite."""
import argparse
import contextlib
import functools
import hashlib
import json
import os
from pathlib import Path
import re

from hf_common import cases, on_device, prepare, summary


class MicroPacket:
    def __init__(self, model):
        self.model=model
        self.tensors={}
        self.handles=[]
        self.current=None
        self.stack=[]
        c=model.config.text_config
        self.layers=sorted({0,next(i for i,t in enumerate(c.layer_types) if t=='full_attention'),
                            *[i for i,m in enumerate(c.kv_sharing_modes) if m=='store'],
                            *[i for i,m in enumerate(c.kv_sharing_modes) if m=='reuse'][:1]})

    def record(self,key,value):
        import torch
        if isinstance(value,(tuple,list)):value=value[0]
        if not isinstance(value,torch.Tensor):return
        value=value.detach().cpu().contiguous().clone()
        assert torch.isfinite(value).all(),key
        self.tensors[key]=value

    def attach(self):
        import torch
        import transformers.models.gemma4.modeling_gemma4 as m
        lm=self.model.model.language_model
        for name in ['embed_tokens','embed_tokens_per_layer','per_layer_model_projection','per_layer_projection_norm']:
            if hasattr(lm,name):
                self.handles.append(getattr(lm,name).register_forward_hook(lambda mod,args,out,n=name:self.record('text_s16.'+n,out)))
        self.project=lm.project_per_layer_inputs if hasattr(lm,'project_per_layer_inputs') else None
        if self.project and lm.hidden_size_per_layer_input:
            def project(*args,**kw):
                out=self.project(*args,**kw);self.record('text_s16.ple_combined',out);return out
            lm.project_per_layer_inputs=project
        for idx in self.layers:
            layer=lm.layers[idx]
            for name in ['q_norm','k_norm','v_norm']:
                if hasattr(layer.self_attn,name):
                    self.handles.append(getattr(layer.self_attn,name).register_forward_hook(lambda mod,args,out,i=idx,n=name:self.record(f'text_s16.layer_{i}.{n}',out)))
            if hasattr(layer,'router'):
                def router_hook(mod,args,out,i=idx):
                    self.record(f'text_s16.layer_{i}.router_probabilities',out[0])
                    self.record(f'text_s16.layer_{i}.router_topk_weights',out[1])
                    self.record(f'text_s16.layer_{i}.router_topk_indices',out[2])
                self.handles.append(layer.router.register_forward_hook(router_hook))
            self.handles.append(layer.self_attn.register_forward_pre_hook(lambda mod,args,kw,i=idx:self.enter(i),with_kwargs=True))
            self.handles.append(layer.self_attn.register_forward_hook(lambda mod,args,out:self.leave()))
            self.handles.append(layer.register_forward_hook(lambda mod,args,out,i=idx:self.record(f'text_s16.layer_{i}.output',out)))
        self.handles.append(self.model.lm_head.register_forward_hook(lambda mod,args,out:self.record('text_s16.logits_before_softcap',out)))
        self.registry=m.ALL_ATTENTION_FUNCTIONS
        self.interface=self.registry.get_interface
        def get_interface(name,default):
            original=self.interface(name,default)
            def attention(module,q,k,v,*args,**kwargs):
                i=self.current
                if i is not None:
                    self.record(f'text_s16.layer_{i}.rope_q',q)
                    self.record(f'text_s16.layer_{i}.rope_k',k)
                    self.record(f'text_s16.layer_{i}.attention_v',v)
                out=original(module,q,k,v,*args,**kwargs)
                if i is not None:self.record(f'text_s16.layer_{i}.attn_out',out[0])
                return out
            return attention
        self.registry.get_interface=get_interface

    def enter(self,i):
        self.stack.append(self.current);self.current=i

    def leave(self):
        self.current=self.stack.pop()

    def detach(self):
        for h in self.handles:h.remove()
        self.registry.get_interface=self.interface
        if self.project:self.model.model.language_model.project_per_layer_inputs=self.project


def write_json(path,value):
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def run(args):
    import torch
    from safetensors.torch import save_file
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration
    if not args.skip_formula_check:
        from verify_hf_formulas import verify
        assert all(v['status']=='PASS' for v in verify(args.model_path)['checks'].values())
    torch.manual_seed(20260404)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    dtype={'bfloat16':torch.bfloat16,'float32':torch.float32}[args.dtype]
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    label=args.label or re.sub(r'.*gemma-4-','',Path(args.model_path).name,flags=re.I).removesuffix('-it')
    processor=AutoProcessor.from_pretrained(args.model_path,local_files_only=True)
    print('LOAD_MODEL',args.model_path,args.device,args.dtype,args.attn_implementation,flush=True)
    # Official audio tower is eager-only. Keep SDPA for text and vision.
    attention_config={'text_config':args.attn_implementation,
                      'vision_config':args.attn_implementation,'audio_config':'eager'}
    model=Gemma4ForConditionalGeneration.from_pretrained(args.model_path,local_files_only=True,dtype=dtype,
            attn_implementation=attention_config).eval().to(args.device)
    data=cases(args.index_dir)
    suite=dict(model_path=str(Path(args.model_path).resolve()),label=label,dtype=args.dtype,
               attn_implementation=args.attn_implementation,seed=20260404,do_sample=False,
               v12_policy=data['vision'][11]['preprocess'],cases=[],frontend_cases=[],tower_counts={},skipped_cases=[])
    with torch.inference_mode():
        # Text S=16 and separate multimodal tower samples live in one finite packet.
        packet=MicroPacket(model)
        batch=prepare(processor,data['text'][0],'text')
        ids=batch['input_ids'][:,:16]
        assert ids.shape[1]==16
        micro_inputs={k:v[:,:16] for k,v in batch.items() if isinstance(v,torch.Tensor) and v.ndim==2 and v.shape[1]==batch['input_ids'].shape[1]}
        micro_inputs=on_device(micro_inputs,args.device,dtype)
        packet.record('text_s16.input_ids',ids)
        packet.attach()
        try:
            outputs=model(**micro_inputs,use_cache=False)
            packet.record('text_s16.logits_after_softcap',outputs.logits)
            cap=model.config.text_config.final_logit_softcapping
            raw=packet.tensors['text_s16.logits_before_softcap']
            raw=raw.to(args.device)
            expected=(torch.tanh(raw/cap)*cap).cpu() if cap is not None else raw.cpu()
            torch.testing.assert_close(packet.tensors['text_s16.logits_after_softcap'],expected,rtol=0,atol=0)
            del outputs
        finally:packet.detach()
        counts={}
        tower_fingerprints={}
        def tower_hook(name):
            def hook(mod,inputs,output):
                if name=='vision':
                    counts[name]=int(output.last_hidden_state.shape[0])
                else:counts[name]=int(output.attention_mask.sum())
                raw=output.last_hidden_state.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                tower_fingerprints[name]=hashlib.sha256(raw).hexdigest()
            return hook
        tower_handles=[]
        if model.model.vision_tower is not None:tower_handles.append(model.model.vision_tower.register_forward_hook(tower_hook('vision')))
        if model.model.audio_tower is not None:tower_handles.append(model.model.audio_tower.register_forward_hook(tower_hook('audio')))
        for kind,case in [('vision',data['vision'][0]),('audio',next(c for c in data['audio'] if c['id']=='A_E2E_01'))]:
            if getattr(model.model,kind+'_tower',None) is None:
                continue
            batch=on_device(prepare(processor,case,kind),args.device,dtype)
            tower=model.model.vision_tower if kind=='vision' else model.model.audio_tower
            handle=tower.register_forward_hook(lambda mod,inp,output,k=kind:packet.record(k+'_tower.last_hidden_state',output.last_hidden_state))
            try:outputs=model(**batch,use_cache=False,logits_to_keep=1)
            finally:handle.remove()
            del outputs,batch
        for kind in ['vision','audio']:
            if getattr(model.model,kind+'_tower',None) is not None:
                assert any(kind+'_tower' in k for k in packet.tensors)
        for idx in packet.layers:
            for name in ['rope_q','rope_k','attn_out']:
                assert f'text_s16.layer_{idx}.{name}' in packet.tensors
        save_file(packet.tensors,str(out/f'golden_micro_{label}.safetensors'),metadata={'text_sequence_length':'16','selected_layers':json.dumps(packet.layers),'dtype':args.dtype})
        suite['micro_summary']={k:summary(v) for k,v in packet.tensors.items()}
        suite['micro_selected_layers']=packet.layers
        del packet,micro_inputs
        # Short frontend boundaries are intentionally evaluated before the tower.
        frontend={}
        for case in data['audio']:
            if not case['id'].startswith('A_FE_'):continue
            if getattr(processor,'feature_extractor',None) is None:
                suite['skipped_cases'].append({'id':case['id'],'reason':'model processor has no audio frontend'})
                continue
            waveform=__import__('numpy').load(case['npy'],allow_pickle=False)
            result=processor.feature_extractor([waveform],sampling_rate=16000,return_tensors='pt',padding=False,pad_to_multiple_of=None,max_length=None,truncation=False)
            info={'id':case['id'],'samples':case['samples'],'features':{}}
            for key,value in result.items():
                tensor=value.detach().cpu().contiguous()
                frontend[case['id']+'.'+key]=tensor
                info['features'][key]=summary(tensor)
            suite['frontend_cases'].append(info)
        if frontend:save_file(frontend,str(out/f'golden_audio_frontend_{label}.safetensors'))
        del frontend
        jobs=[(kind,case) for kind in ['text','vision','audio'] for case in data[kind]
              if not case['id'].startswith('A_FE_')]
        if args.case_ids:jobs=[j for j in jobs if j[1]['id'] in args.case_ids.split(',')]
        for kind,case in jobs:
            ident=case['id'];counts.clear();tower_fingerprints.clear()
            if kind!='text' and getattr(model.model,kind+'_tower',None) is None:
                suite['skipped_cases'].append({'id':ident,'reason':f'model config has no {kind} tower'})
                continue
            print('CASE_START',ident,flush=True)
            batch=on_device(prepare(processor,case,kind),args.device,dtype)
            prompt_ids=batch['input_ids'][0].cpu().tolist()
            limit=24 if ident=='A_LONG_30S' else 16
            generated=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=limit,
                                     return_dict_in_generate=True,output_logits=True,use_cache=True)
            all_ids=generated.sequences[0].cpu().tolist()
            records=[]
            for logits in generated.logits:
                logits=logits[0]
                assert torch.isfinite(logits).all(),ident
                values,indices=torch.topk(logits,5)
                bits=values.to(torch.bfloat16).cpu().view(torch.uint16).tolist()
                records.append({'token_ids':indices.cpu().tolist(),'logits':values.float().cpu().tolist(),
                                'bf16_hex':[f'{v:04x}' for v in bits]})
            item=dict(id=ident,kind=kind,prompt_token_ids=prompt_ids,token_ids=all_ids,
                      generated_token_ids=all_ids[len(prompt_ids):],decoded_text=processor.tokenizer.decode(all_ids[len(prompt_ids):],skip_special_tokens=False),
                      max_new_tokens=limit,top5=records,tower_tokens=dict(counts),tower_sha256=dict(tower_fingerprints))
            assert len(records)==len(item['generated_token_ids'])
            if kind=='vision':
                placeholder=int((batch['input_ids']==model.config.image_token_id).sum())
                assert counts['vision']==placeholder,(ident,counts,placeholder)
                item['processor_placeholder_tokens']=placeholder
                if ident=='V12':assert placeholder==1008,(ident,placeholder)
            if kind=='audio':
                placeholder=int((batch['input_ids']==model.config.audio_token_id).sum())
                assert counts['audio']==placeholder,(ident,counts,placeholder)
                item['processor_placeholder_tokens']=placeholder
                if ident=='A_LONG_30S':assert placeholder==750,(ident,placeholder)
            suite['tower_counts'][ident]=dict(counts)
            suite['cases'].append(item)
            write_json(out/f'golden_suite_{label}.json',suite)
            print('CASE_DONE',ident,'new_tokens',len(item['generated_token_ids']),'tower',counts,flush=True)
            del generated,batch
        for h in tower_handles:h.remove()
        if not args.case_ids:
            assert len(suite['cases'])+len(suite['frontend_cases'])+len(suite['skipped_cases'])==61
            if label=='E2B':assert len(suite['cases'])==47 and len(suite['frontend_cases'])==14
        suite['complete']=not bool(args.case_ids)
        suite['peak_allocated_bytes']=int(torch.cuda.max_memory_allocated()) if str(args.device).startswith('cuda') else None
        write_json(out/f'golden_suite_{label}.json',suite)
    print('GOLDEN_DONE',out,'cases',len(suite['cases']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model-path',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--attn-implementation',choices=['eager','sdpa'],default='eager')
    p.add_argument('--dtype',choices=['bfloat16','float32'],default='bfloat16')
    p.add_argument('--device',default='cuda:0');p.add_argument('--label')
    p.add_argument('--index-dir',default='tests/gemma4/benchmarks')
    p.add_argument('--case-ids',help='Diagnostic subset only; marked incomplete in output')
    p.add_argument('--skip-formula-check',action='store_true')
    run(p.parse_args())
