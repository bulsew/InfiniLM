"""Shared offline processor inputs. Paths in JSON are relative to repo root."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
from pathlib import Path
import numpy as np
from PIL import Image


def cases(index_dir='tests/gemma4/benchmarks'):
    root=Path(index_dir)
    return {kind:json.loads((root/name).read_text())['cases'] for kind,name in [
        ('text','prompts_20.json'),('vision','vision_22.json'),('audio','audio_cases.json')]}


def prepare(processor,case,kind):
    prompt=case['prompt']
    settings={}
    if kind=='text':
        messages=[{'role':'user','content':[{'type':'text','text':prompt}]}]
    elif kind=='vision':
        images=[]
        for name in case['images']:
            image=Image.open(name).convert('RGB')
            scale=case.get('preprocess',{}).get('integer_upscale',1)
            if scale!=1:image=image.resize((image.width*scale,image.height*scale),Image.Resampling.NEAREST)
            images.append(image)
        settings['images_kwargs']={'max_soft_tokens':case['max_soft_tokens']}
        if 'preprocess' in case:settings['images_kwargs']['do_resize']=case['preprocess']['do_resize']
        if case.get('multi_turn'):
            messages=[{'role':'user','content':[{'type':'image','image':images[0]},{'type':'text','text':'请记住这张红底图。'}]},
                      {'role':'assistant','content':[{'type':'text','text':'我会根据图片内容进行比较。'}]},
                      {'role':'user','content':[{'type':'image','image':images[1]},{'type':'text','text':'现在加入绿底图，留意数字。'}]},
                      {'role':'assistant','content':[{'type':'text','text':'已看到第二张图。'}]},
                      {'role':'user','content':[{'type':'image','image':images[2]},{'type':'text','text':prompt}]}]
        else:
            messages=[{'role':'user','content':[{'type':'image','image':im} for im in images]+[{'type':'text','text':prompt}]}]
    else:
        audio=np.load(case['npy'],allow_pickle=False)
        assert audio.dtype==np.float32 and len(audio)==case['samples']
        messages=[{'role':'user','content':[{'type':'audio','audio':audio},{'type':'text','text':prompt}]}]
        settings['audio_kwargs']={'sampling_rate':16000}
    batch=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,processor_kwargs={'return_tensors':'pt',**settings})
    return batch


def on_device(batch,device,dtype):
    import torch
    return {k:(v.to(device=device,dtype=dtype) if v.is_floating_point() else v.to(device)) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


def summary(tensor):
    x=tensor.detach().float().cpu()
    import torch
    assert torch.isfinite(x).all()
    return {'shape':list(tensor.shape),'dtype':str(tensor.dtype),
            'min':float(x.min()) if x.numel() else None,'max':float(x.max()) if x.numel() else None,
            'sum':float(x.double().sum()),'l2':float(x.double().square().sum().sqrt())}
