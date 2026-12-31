#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
export GEMMA4_SYNC_DEBUG=0
mkdir -p build/gemma4-step5.2
mx-smi > build/gemma4-step5.2/baseline-smi.log
python3 -u - <<'PY' > build/gemma4-step5.2/gpu-smoke.log 2>&1
import torch
assert int(torch._C._GLIBCXX_USE_CXX11_ABI)==1
x=torch.ones(16,16,device='cuda',dtype=torch.bfloat16)
y=x@x;torch.cuda.synchronize();assert y.eq(16).all()
print('GPU_BASIC_SMOKE_PASS',torch.__version__,'ABI=1','value=',y[0,0].item())
PY
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step5.2/validation-build.log 2>&1
g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" \
    tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step5.2/libaudio_copy_guard.so
for mode in formulas frontend reference real rejection; do
    env LD_PRELOAD="$PWD/build/gemma4-step5.2/libaudio_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
        python3 -u tests/gemma4/test_step5_2_audio_conformer.py --mode "$mode" \
        > "build/gemma4-step5.2/$mode.log" 2>&1
done
# This runs the actual complete historical validation chain, including two
# official Golden generations. No cached PASS marker substitutes for execution.
bash scripts/gemma4/validate_step5_1.sh > build/gemma4-step5.2/step5_1-regression.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
import re
import subprocess
import time
r=Path('build/gemma4-step5.2');start=(r/'baseline-smi.log').stat().st_mtime
reports={n:json.loads((r/(n+'.json')).read_text()) for n in ['formulas','frontend','reference','real','rejection']}
for name in reports:
    assert (r/(name+'.json')).stat().st_mtime>=start,name
    assert 'STEP_5_2_'+name.upper()+'_PASS' in (r/(name+'.log')).read_text(),name
f=reports['formulas'];fe=reports['frontend'];real=reports['real'];rejection=reports['rejection']
assert len(f['configs'])==4 and [x['has_audio_tower'] for x in f['configs']]==[True,True,False,False]
assert all(x['matched_fields']==17 for x in f['configs'][:2])
assert len(fe['rows'])==14 and all(x['max_abs']==0 for x in fe['rows'])
assert fe['rows'][0]['frames']==0
assert real['residency']['checkpoint_ledger']==dict(raw=2011,text=540,vision=659,audio=752,skipped_shared=60)
assert real['residency']['weights']['cpu_tensors']==0 and real['residency']['device_clipping_scalars']==480
assert len(real['rows'])==5
for row in real['rows']:
    assert min(row['features']['cos_sim'],row['tower']['cos_sim'])>.9999,row['case']
    assert row['copies']['d2h_bytes']==0 and row['prefill_calls']==1 and row['decode_call_delta']==0
    assert row['audit']['pool']['in_use_bytes']==0
    assert abs(row['after_trim']['used_mib']-real['baseline']['used_mib'])<=2
long=next(x for x in real['rows'] if x['case']=='A_LONG_30S')
assert (long['samples'],long['valid_frames'],long['tokens'])==(480000,2999,750)
assert len(rejection['rows'])==20 and all(x['status']=='PASS' for x in rejection['rows'])
launches=0
for p in Path('csrc/models/gemma4').rglob('*'):
    if not p.is_file():continue
    text=p.read_text();assert not re.search(r'E2B|E4B|31B|26B|INFINI_DEVICE_CPU',text,re.I),p
    if p.suffix=='.maca':
        n=text.count('<<<');checks=len(re.findall(r'>>>\s*\([^;]*;\s*GEMMA4_CHECK_KERNEL_LAUNCH\(',text))
        assert n==checks,(p,n,checks);launches+=n
old=Path('build/gemma4-step5.1/acceptance.json')
assert old.stat().st_mtime>=start
assert all(v=='PASS' for v in json.loads(old.read_text())['gates'].values())
assert 'STEP_5_1_ALL_6_GATES_PASS' in (r/'step5_1-regression.log').read_text()
subprocess.run(['git','submodule','foreach','--recursive','test -z "$(git status --porcelain)"'],check=True)
assert not subprocess.check_output(['git','-C','third_party/InfiniCore','status','--porcelain'],text=True).strip()
pattern=r'(\d+)\s*/\s*\d+\s*MiB'
baseline=int(re.search(pattern,(r/'baseline-smi.log').read_text()).group(1))
deadline=time.monotonic()+15
while True:
    raw=subprocess.check_output(['mx-smi'],text=True);final=int(re.search(pattern,raw).group(1))
    if abs(final-860)<=2 and abs(final-baseline)<=2 or time.monotonic()>=deadline:break
    time.sleep(.5)
assert abs(baseline-860)<=2 and abs(final-860)<=2 and abs(final-baseline)<=2,(baseline,final)
(r/'after-smi.log').write_text(raw)
result=dict(gates={k:'PASS' for k in ['official_formulas_and_configs','frontend_14_exact','pretrained_audio_and_cleanup',
    'unsupported_audio_double_rejection','static_and_full_history','memory_cleanup']},frontend_cases=14,audio_cases=5,
    audio_min_cos=min(x['features']['cos_sim'] for x in real['rows']),tower_min_cos=min(x['tower']['cos_sim'] for x in real['rows']),
    audio_min_token_cos=min(x['features']['min_token_cos'] for x in real['rows']),rejection_cases=len(rejection['rows']),
    long_samples=long['samples'],long_tokens=long['tokens'],launch_sites=launches,checked_launch_sites=launches,
    baseline_mib=baseline,after_exit_mib=final,decode_simulated=True)
(r/'acceptance.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(result,indent=2));print('STEP_5_2_ALL_6_GATES_PASS')
PY
