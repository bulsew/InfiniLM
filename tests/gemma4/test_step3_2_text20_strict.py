"""Strict native C++ decode against the saved official greedy suite."""
import ctypes
import argparse
import json
from pathlib import Path
import torch
from infinilm.models import load_model
from test_step3_2_layerwise_dense import download

ROOT=Path(__file__).resolve().parents[2]


def main(args):
    torch.set_num_threads(8)
    suite=json.loads((ROOT/'artifacts/gemma4_golden/E2B/golden_suite_E2B.json').read_text())
    ids={x['id'] for x in json.loads((ROOT/'tests/gemma4/benchmarks/prompts_20.json').read_text())['cases']}
    cases=[x for x in suite['cases'] if x['kind']=='text' and x['id'] in ids]
    assert len(cases)==20
    guard=ctypes.CDLL(None)
    assert hasattr(guard,'gemma4_decode_guard_begin'), 'Run with the decode copy monitor preloaded'
    for symbol in ['gemma4_decode_guard_count','gemma4_decode_guard_bytes','gemma4_decode_guard_max']:
        getattr(guard,symbol).restype=ctypes.c_uint64
    model,audit=load_model(args.model_dir,max_seq_len=512);report=dict(weight_audit=audit,cases=[])
    cache=model.cache_pointer_audit()
    for entry in cache:
        source=cache[entry['source']]
        assert entry['k_ptr']==source['k_ptr'] and entry['v_ptr']==source['v_ptr']
    report['cache_pointer_audit']=cache
    for case in cases:
        if args.limit and len(report['cases'])>=args.limit:break
        prompt=case['prompt_token_ids'];ref=case['generated_token_ids'][:16]
        guard.gemma4_decode_guard_begin()
        try: generated=model.generate(prompt,16,[1,106])
        finally: guard.gemma4_decode_guard_end()
        observed=dict(calls=guard.gemma4_decode_guard_count(),bytes=guard.gemma4_decode_guard_bytes(),max_bytes=guard.gemma4_decode_guard_max())
        assert observed['calls']==len(generated) and observed['bytes']==8*len(generated) and observed['max_bytes']==8,observed
        match=generated==ref
        row=dict(id=case['id'],match=match,generated=generated,reference=ref,copy_audit=model.decode_copy_audit(),observed_d2h=observed)
        assert row['copy_audit']['d2h_bytes']==8*len(generated)
        if not match:
            first=next((i for i,(a,b) in enumerate(zip(generated,ref)) if a!=b),min(len(generated),len(ref)))
            row['first_divergence']=first
            if first<len(ref):
                # Explicit diagnostic path only; not part of native decode.
                model.reset_cache(512)
                pointer=model.forward_logits_at_last_token(prompt+ref[:first])
                logits=download(pointer,[262144]).float()
                values,tokens=torch.topk(logits,5)
                row['cpp_top5']=dict(token_ids=tokens.tolist(),logits=values.tolist())
                row['hf_top5']=case['top5'][first]
                a=ref[first];b=generated[first]
                raw=lambda x:int(torch.tensor(x).bfloat16().view(torch.int16))
                # The HF top-5 difference measures decisiveness of the reference.
                hf=case['top5'][first]
                if b in hf['token_ids']:
                    index=hf['token_ids'].index(b)
                    margin=abs(raw(hf['logits'][0])-raw(hf['logits'][index]))
                else:margin=99999
                row['hf_margin_bf16_ulp']=margin
        report['cases'].append(row)
        report['strict_matches']=sum(r['match'] for r in report['cases'])
        Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(row),flush=True)
    if not args.limit:
        assert report['strict_matches']>=19,report['strict_matches']
        assert all(r['match'] or r.get('hf_margin_bf16_ulp',99999)<=2 for r in report['cases'])
        print('STEP_3_2_TEXT20_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-dir',default='/data/models/gemma-4-E2B-it');p.add_argument('--output',default='build/gemma4-step3.2/text20.json');p.add_argument('--limit',type=int,default=0);main(p.parse_args())
