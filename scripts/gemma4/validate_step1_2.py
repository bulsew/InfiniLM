"""Compare complete independent Golden runs and check all five gates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time


def main(args):
    import torch
    from safetensors import safe_open
    first=Path(args.first);second=Path(args.second)
    reports=[json.loads((d/f'golden_suite_{args.label}.json').read_text()) for d in [first,second]]
    expected=[f'T{i:02}' for i in range(1,21)]+[f'V{i:02}' for i in range(1,23)]+[f'A_E2E_{i:02}' for i in range(1,5)]+['A_LONG_30S']
    count=0;micro_counts=[]
    for report in reports:
        assert report['complete'] and [c['id'] for c in report['cases']]==expected
        assert len(report['frontend_cases'])==14
        assert report['tower_counts']['V12']['vision']==1008
        assert report['tower_counts']['A_LONG_30S']['audio']==750
        for case in report['cases']:
            assert case['token_ids']==case['prompt_token_ids']+case['generated_token_ids']
            assert len(case['top5'])==len(case['generated_token_ids'])
            for step in case['top5']:
                assert len(step['token_ids'])==len(step['logits'])==len(step['bf16_hex'])==5
                assert all(math.isfinite(v) for v in step['logits'])
                bits=torch.tensor(step['logits'],dtype=torch.float32).to(torch.bfloat16).view(torch.uint16).tolist()
                assert step['bf16_hex']==[f'{v:04x}' for v in bits]
    for a,b in zip(reports[0]['cases'],reports[1]['cases'],strict=True):
        assert a['id']==b['id'] and a['token_ids']==b['token_ids'],a['id']
        count+=len(a['generated_token_ids'])
    for directory in [first,second]:
        with safe_open(directory/f'golden_micro_{args.label}.safetensors',framework='pt',device='cpu') as f:
            keys=list(f.keys());micro_counts.append(len(keys))
            assert f.get_tensor('text_s16.input_ids').shape[1]==16
            for key in keys:assert torch.isfinite(f.get_tensor(key)).all(),key
            assert any(k.startswith('vision_tower') for k in keys)
            assert any(k.startswith('audio_tower') for k in keys)
        with safe_open(directory/f'golden_audio_frontend_{args.label}.safetensors',framework='pt',device='cpu') as f:
            assert len(f.keys())==28
            for key in f.keys():assert torch.isfinite(f.get_tensor(key)).all(),key
    bench1=json.loads(Path(args.bench_first).read_text());bench2=json.loads(Path(args.bench_second).read_text())
    assert bench1==bench2 and len(bench1)==63
    for p,digest in bench1.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest,p
    formulas=json.loads(Path(args.formulas).read_text())
    assert len(formulas['checks'])==6 and all(c['status']=='PASS' for c in formulas['checks'].values())
    audit=json.loads(Path(args.audit).read_text())
    assert audit['summary']['0d_scalar_count']==928 and audit['summary']['elapsed_seconds']<.5
    assert all(f['exact_size'] for f in audit['files'])
    pattern=r'(\d+)\s*/\s*(\d+)\s*MiB'
    baseline=int(re.search(pattern,Path(args.baseline).read_text()).group(1))
    deadline=time.monotonic()+15
    while True:
        smi=subprocess.check_output(['mx-smi'],text=True)
        after=int(re.search(pattern,smi).group(1))
        if abs(after-baseline)<=2 or time.monotonic()>=deadline:break
        time.sleep(.5)
    assert abs(after-baseline)<=2,(baseline,after)
    result=dict(gates={name:'PASS' for name in ['official_formulas','header_audit','offline_assets_and_soft_tokens','golden_determinism_and_finite','gpu_memory_cleanup']},
                cases_identical=47,generated_tokens_compared=count,benchmark_files_identical=63,
                micro_tensor_counts=micro_counts,vision_v12_tokens=1008,audio_30s_tokens=750,
                baseline_mib=baseline,after_exit_mib=after,delta_mib=abs(after-baseline),
                audit_seconds=audit['summary']['elapsed_seconds'])
    Path(args.output_json).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));print(smi);print('STEP_1_2_ALL_5_GATES_PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--first',required=True);p.add_argument('--second',required=True);p.add_argument('--label',default='E2B')
    p.add_argument('--bench-first',default='build/gemma4-step1.2/bench1.json');p.add_argument('--bench-second',default='build/gemma4-step1.2/bench2.json')
    p.add_argument('--formulas',default='build/gemma4-step1.2/formulas.json');p.add_argument('--audit',default='build/gemma4-step1.2/audit.json')
    p.add_argument('--baseline',default='/data/.restore/step1_2_baseline.log');p.add_argument('--output-json',default='build/gemma4-step1.2/acceptance.json')
    main(p.parse_args())
