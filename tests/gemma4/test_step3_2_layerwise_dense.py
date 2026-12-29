"""Real S=16 golden comparisons; bulk D2H is restricted to enabled debug probes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import ctypes
import json
from pathlib import Path
import torch
import _infinilm
import torch.nn.functional as F
from safetensors.torch import load_file
from infinilm.models import load_model

ROOT=Path(__file__).resolve().parents[2]


def download(ptr, shape):
    y=torch.empty(shape,dtype=torch.bfloat16,device='cpu')
    rt=ctypes.CDLL('/opt/maca/lib/libmcruntime.so')
    rt.mcMemcpy.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
    rt.mcDeviceSynchronize.restype=ctypes.c_int
    assert rt.mcDeviceSynchronize()==0
    assert rt.mcMemcpy(y.data_ptr(),ptr,y.numel()*2,2)==0
    return y


def metric(a,b):
    a,b=a.float().flatten(),b.float().flatten()
    return dict(cos_sim=float(F.cosine_similarity(a.double(),b.double(),dim=0)),
                max_abs=float((a-b).abs().max()),finite=bool(torch.isfinite(a).all()))


def main(args):
    torch.set_num_threads(8)
    assert _infinilm.gemma4_factory_registered()
    model,audit=load_model(args.model_dir,max_seq_len=512)
    assert audit['cpu_tensors']==0 and audit['skipped_shared_projections']==40
    for operation in [lambda:model.reset_cache(0),lambda:model.forward_logits_at_last_token([-1]),lambda:model.generate([2],513,[])]:
        try:operation()
        except (RuntimeError,ValueError):pass
        else:raise AssertionError('invalid decoder request accepted')
    golden=load_file(str(ROOT/'artifacts/gemma4_golden/E2B/golden_micro_E2B.safetensors'))
    model.enable_probes(True)
    ids=golden['text_s16.input_ids'].flatten().tolist()
    model.forward_logits_at_last_token(ids,True)
    results=[]
    for key,(ptr,shape) in model.probe_views().items():
        if key in golden:
            y=download(ptr,shape);ref=golden[key]
            if y.shape!=ref.shape:raise AssertionError((key,y.shape,ref.shape))
            m=dict(key=key,**metric(y,ref));results.append(m);print(json.dumps(m),flush=True)
    expected={key for key in golden if key.startswith('text_s16.') and key!='text_s16.input_ids' and '.attention_v' not in key}
    assert {m['key'] for m in results}==expected, (expected-{m['key'] for m in results})
    probes=model.probe_views()
    logits=download(*probes['text_s16.logits_after_softcap'])
    prediction=int(logits[0,-1].float().argmax());reference=int(golden['text_s16.logits_after_softcap'][0,-1].float().argmax())
    report=dict(audit=audit,comparisons=results,first_prediction=prediction,reference_prediction=reference)
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    assert next(m['cos_sim'] for m in results if m['key']=='text_s16.layer_0.output')>.99999
    assert next(m['cos_sim'] for m in results if m['key']=='text_s16.logits_after_softcap')>.9999
    assert prediction==reference,(prediction,reference)
    assert all(m['finite'] for m in results)
    print('STEP_3_2_LAYERWISE_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-dir',default='/data/models/gemma-4-E2B-it');p.add_argument('--output',default='build/gemma4-step3.2/layerwise.json');main(p.parse_args())
