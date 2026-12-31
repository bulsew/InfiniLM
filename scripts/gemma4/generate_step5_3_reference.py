import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import sys,json,inspect
from pathlib import Path
sys.path.insert(0,'scripts/gemma4')
from hf_common import cases,prepare,on_device
import torch,numpy as np
from PIL import Image
from transformers import AutoProcessor,Gemma4ForConditionalGeneration,Gemma4Config
from transformers.models.gemma4 import modeling_gemma4 as hf
from safetensors.torch import save_file

OUT=Path('build/gemma4-step5.3');MODEL='/data/models/gemma-4-E2B-it'
OUT.mkdir(parents=True,exist_ok=True)

torch.set_num_threads(8);torch.manual_seed(20260404)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.use_deterministic_algorithms(True)
proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
data=cases()

def mixed(order):
    images=[Image.open(p).convert('RGB') for p in data['vision'][18]['images']]
    audio=np.load(data['audio'][14]['npy'])
    v=[{'type':'image','image':p} for p in images]
    a=[{'type':'audio','audio':audio}]
    content=(v+a if order=='IA' else a+v)+[{'type':'text','text':'请结合这两张图片和音频，用一句话回答你观察到的内容。'}]
    return proc.apply_chat_template([{'role':'user','content':content}],tokenize=True,add_generation_prompt=True,
        return_dict=True,processor_kwargs={'return_tensors':'pt','images_kwargs':{'max_soft_tokens':70},'audio_kwargs':{'sampling_rate':16000}})

model=Gemma4ForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
    attn_implementation={'text_config':'eager','vision_config':'eager','audio_config':'eager'}).eval().to('cuda')
lm=model.model.language_model
packet={};rows=[];active=[None];first=[True];capture=[False]
selected={'V01','V12','V19','V20','A_E2E_01','A_LONG_30S','M_IA','M_AI'}
def pre(mod,args,kw):
    if not first[0]:return
    name=active[0]
    if name in selected:
        packet[name+'.merged']=kw['inputs_embeds'].detach().cpu().contiguous()
        packet[name+'.identity']=kw['per_layer_inputs'].detach().cpu().contiguous()
        for k,m in kw['attention_mask'].items():packet[name+'.mask.'+k]=(m==0).detach().cpu().contiguous()
    first[0]=False;capture[0]=True
lm.register_forward_pre_hook(pre,with_kwargs=True)
orig=lm.project_per_layer_inputs
def project(*a,**kw):
    out=orig(*a,**kw)
    if capture[0] and active[0] in selected:packet[active[0]+'.ple']=out.detach().cpu().contiguous()
    capture[0]=False
    return out
lm.project_per_layer_inputs=project
jobs=[('vision',c) for c in data['vision']]+[('audio',c) for c in data['audio'][14:]]+[('mixed',{'id':'M_IA','order':'IA'}),('mixed',{'id':'M_AI','order':'AI'})]
old={c['id']:c for c in json.loads(Path('artifacts/gemma4_golden/E2B/golden_suite_E2B.json').read_text())['cases']}
with torch.inference_mode():
    for kind,case in jobs:
        name=case['id'];print('REFERENCE_START',name,flush=True)
        cpu=mixed(case['order']) if kind=='mixed' else prepare(proc,case,kind)
        ids=cpu['input_ids'][0].tolist();types=cpu.get('mm_token_type_ids',torch.zeros_like(cpu['input_ids']))[0].tolist()
        for k,v in cpu.items():
            if isinstance(v,torch.Tensor):packet[name+'.input.'+k]=v.contiguous()
        active[0]=name;first[0]=True
        batch=on_device(cpu,'cuda',torch.bfloat16);limit=24 if name=='A_LONG_30S' else 16
        gen=model.generate(**batch,max_new_tokens=limit,do_sample=False,num_beams=1,use_cache=True,output_logits=True,return_dict_in_generate=True)
        output=gen.sequences[0,len(ids):].cpu().tolist()
        packet[name+'.first_logits']=gen.logits[0].cpu().contiguous()
        top=[]
        for logits in gen.logits:
            val,idx=logits[0].topk(5)
            top.append(dict(ids=idx.cpu().tolist(),values=val.float().cpu().tolist()))
        row=dict(id=name,kind=kind,input_ids=ids,mm_types=types,tokens=output,top5=top,limit=limit,
                 image_tokens=ids.count(model.config.image_token_id),audio_tokens=ids.count(model.config.audio_token_id),
                 markers=[dict(position=i,id=t,type=types[i]) for i,t in enumerate(ids) if t in [255999,258882,256000,258883]])
        if name in old:assert output==old[name]['generated_token_ids'],name
        rows.append(row)
        print('REFERENCE_PASS',name,'tokens',output,'images',row['image_tokens'],'audio',row['audio_tokens'],flush=True)
        del gen,batch,cpu;torch.cuda.empty_cache()
from transformers import masking_utils
objects={n:getattr(hf,n) for n in ['create_masks_for_vision_model','get_block_sequence_ids_for_mask']}
for cls,names in [(hf.Gemma4Model,['get_placeholder_mask','get_image_features','forward']),
                  (hf.Gemma4TextModel,['get_per_layer_inputs','project_per_layer_inputs','_maybe_slice_kv_shared_inputs','forward'])]:
    for name in names:objects[cls.__name__+'.'+name]=getattr(cls,name)
for name in ['sliding_window_overlay','blockwise_overlay']:objects['masking_utils.'+name]=getattr(masking_utils,name)
sources={}
for name,obj in objects.items():
    obj=inspect.unwrap(obj)
    lines,start=inspect.getsourcelines(obj)
    sources[name]=dict(first=start,last=start+len(lines)-1,file=inspect.getsourcefile(obj))
save_file(packet,str(OUT/'reference.safetensors'))
(OUT/'reference.json').write_text(json.dumps(dict(rows=rows,source=sources),ensure_ascii=False,indent=2)+'\n')
print('STEP_5_3_REFERENCE_PASS',len(rows),flush=True)
