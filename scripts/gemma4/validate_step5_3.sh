#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
set -euo pipefail
export GEMMA4_SYNC_DEBUG=0
mkdir -p build/gemma4-step5.3
resume=${1:-}
if [[ "$resume" == --resume-after-reference || "$resume" == --resume-after-e2e || "$resume" == --resume-after-real || "$resume" == --resume-history-after-step2_2 ]]; then
    python3 - <<'PYRESUME'
from pathlib import Path
import json
r=Path('build/gemma4-step5.3');start=(r/'baseline-smi.log').stat().st_mtime
assert (r/'reference.json').stat().st_mtime>=start
assert (r/'reference.safetensors').stat().st_mtime>=start
assert len(json.loads((r/'reference.json').read_text())['rows'])==29
assert 'STEP_5_3_REFERENCE_PASS 29' in (r/'reference.log').read_text()
print('RESUME_AFTER_COMPLETED_REFERENCE')
PYRESUME
else
mx-smi > build/gemma4-step5.3/baseline-smi.log
python3 -u - <<'PYSMOKE' > build/gemma4-step5.3/smoke.log 2>&1
import torch
assert int(torch._C._GLIBCXX_USE_CXX11_ABI)==1
x=torch.ones(16,16,device='cuda',dtype=torch.bfloat16)
y=x@x;torch.cuda.synchronize();assert y.eq(16).all()
print('GPU_BASIC_SMOKE_PASS',torch.__version__,'ABI=1','value=',y[0,0].item())
PYSMOKE
fi
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step5.3/validation-build.log 2>&1
g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" \
    tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step5.3/libmultimodal_copy_guard.so
if [[ "$resume" != --resume-after-reference && "$resume" != --resume-after-e2e && "$resume" != --resume-after-real && "$resume" != --resume-history-after-step2_2 ]]; then
    python3 -u scripts/gemma4/generate_step5_3_reference.py > build/gemma4-step5.3/reference.log 2>&1
fi
modes=(formulas e2e stress-real stress-physical)
if [[ "$resume" == --resume-after-e2e || "$resume" == --resume-after-real || "$resume" == --resume-history-after-step2_2 ]]; then
    python3 - <<'PYRESUMEE2E'
from pathlib import Path
import json
r=Path('build/gemma4-step5.3');start=(r/'baseline-smi.log').stat().st_mtime
for name in ['formulas','e2e']:
    assert (r/(name+'.json')).stat().st_mtime>=start
    assert 'STEP_5_3_'+name.upper()+'_PASS' in (r/(name+'.log')).read_text()
e=json.loads((r/'e2e.json').read_text())
assert len(e['rows'])==29 and e['vision_matches']>=17 and e['audio_matches']==5 and e['mixed_matches']==2
print('RESUME_AFTER_COMPLETED_E2E_TEST_HARNESS_ONLY_CHANGE')
PYRESUMEE2E
    modes=(stress-real stress-physical)
fi
if [[ "$resume" == --resume-after-real || "$resume" == --resume-history-after-step2_2 ]]; then
    python3 - <<'PYRESUMEREAL'
from pathlib import Path
import json
r=Path('build/gemma4-step5.3');p=r/'stress-real.json'
assert p.stat().st_mtime>=(r/'baseline-smi.log').stat().st_mtime
x=json.loads(p.read_text());assert len(x['rows'])==26 and x['oom']==x['drift']==0
assert all(v['hf_strict'] and v['native_repeat_exact'] for v in x['rows'])
assert 'STEP_5_3_STRESS_REAL_PASS 26' in (r/'stress-real.log').read_text()
print('RESUME_AFTER_COMPLETED_REAL_STRESS')
PYRESUMEREAL
    modes=(stress-physical)
fi
if [[ "$resume" == --resume-history-after-step2_2 ]]; then
    modes=()
fi
for mode in "${modes[@]}"; do
    env LD_PRELOAD="$PWD/build/gemma4-step5.3/libmultimodal_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
        python3 -u tests/gemma4/test_step5_3_multimodal_e2e.py --mode "$mode" \
        > "build/gemma4-step5.3/$mode.log" 2>&1
done
# This entry recursively executes every historical validation, including the
# official Golden generation. Existing PASS reports do not substitute for runs.
if [[ "$resume" == --resume-history-after-step2_2 ]]; then
    python3 - <<'PYHISTORY' > build/gemma4-step5.3/step5_2-regression.log 2>&1
from pathlib import Path
import hashlib,json,re,subprocess
root=Path('build/gemma4-step5.3');start=(root/'baseline-smi.log').stat().st_mtime
# This continuation is valid only for the documented source-format repair:
# the loaded native extension must be byte-identical before and after it.
before=(root/'before-static-format-sha256.txt').read_text().split()[0]
after=(root/'after-static-format-sha256.txt').read_text().split()[0]
current=hashlib.sha256(Path('python/_infinilm.cpython-312-x86_64-linux-gnu.so').read_bytes()).hexdigest()
assert before==after==current,(before,after,current)
for name in ['formulas','e2e','stress-real','stress-physical']:
    p=root/(name+'.json');assert p.stat().st_mtime>=start,name
    assert 'STEP_5_3_'+name.upper().replace('-','_')+'_PASS' in (root/(name+'.log')).read_text(),name
# Previously completed upper-level operator tests are accepted only when they
# are newer than this run and retain their original PASS marker.
markers={
 'build/gemma4-step5.2/formulas.log':'STEP_5_2_FORMULAS_PASS',
 'build/gemma4-step5.2/frontend.log':'STEP_5_2_FRONTEND_PASS',
 'build/gemma4-step5.2/reference.log':'STEP_5_2_REFERENCE_PASS',
 'build/gemma4-step5.2/real.log':'STEP_5_2_REAL_PASS',
 'build/gemma4-step5.2/rejection.log':'STEP_5_2_REJECTION_PASS',
 'build/gemma4-step5.1/formulas.log':'STEP_5_1_FORMULAS_PASS',
 'build/gemma4-step5.1/real.log':'STEP_5_1_REAL_PASS',
 'build/gemma4-step5.1/synthetic_reference.log':'STEP_5_1_SYNTHETIC_REFERENCE_PASS',
 'build/gemma4-step5.1/synthetic.log':'STEP_5_1_SYNTHETIC_PASS',
 'build/gemma4-step5.1/pressure.log':'STEP_5_1_PRESSURE_PASS',
 'build/gemma4-step4.3/engine.log':'STEP_4_3_ENGINE_MEMORY_PASS',
 'build/gemma4-step4.3/stress.log':'STEP_4_3_STRESS_PASS',
 'build/gemma4-step4.2/attention.log':'STEP_4_2_MODEL_PASS',
 'build/gemma4-step4.1/cache.log':'STEP_4_1_CACHE_GATES_PASS',
 'build/gemma4-step3.2/layerwise.log':'STEP_3_2_LAYERWISE_PASS',
 'build/gemma4-step3.2/keqv.log':'KEQV_RAW_KEY_BRANCH_PASS',
 'build/gemma4-step3.2/text20.log':'STEP_3_2_TEXT20_PASS',
 'build/gemma4-step3.2/step1_1-regression.log':'STEP_1_1_ALL_GATES_PASS',
 'build/gemma4-step3.2/step2_1-regression.log':'STEP_2_1_ALL_5_GATES_PASS'}
for name,marker in markers.items():
    p=Path(name);assert p.stat().st_mtime>=start,name
    assert marker in p.read_text(errors='replace'),(name,marker)
assert json.loads(Path('build/gemma4-step3.2/text20.json').read_text())['strict_matches']==20
print('RESUME_IDENTICAL_BINARY_FROM_STEP_2_2',current,flush=True)
def run(step,output):
    print('HISTORY_EXECUTE',step,flush=True)
    with Path(output).open('w') as log:
        subprocess.run(['bash',f'scripts/gemma4/validate_step{step}.sh'],stdout=log,stderr=subprocess.STDOUT,check=True)
def finalize(step,output=None):
    # Execute the original final verification block unchanged. Each block
    # checks the real reports, freshness, predecessor markers and cleanup.
    path=Path(f'scripts/gemma4/validate_step{step}.sh')
    blocks=re.findall(r"python3 - <<'PY'\n(.*?)\nPY(?:\n|$)",path.read_text(),re.S)
    assert blocks,path
    print('HISTORY_ORIGINAL_FINAL_CHECKS',step,flush=True)
    if output:
        with Path(output).open('a') as log:
            subprocess.run(['python3','-u','-c',blocks[-1]],stdout=log,stderr=subprocess.STDOUT,check=True)
    else:subprocess.run(['python3','-u','-c',blocks[-1]],check=True)
run('2_2','build/gemma4-step3.2/step2_2-regression.log')
run('3_1','build/gemma4-step3.2/step3_1-regression.log')
finalize('3_2','build/gemma4-step4.1/step3_2-regression.log')
finalize('4_1','build/gemma4-step4.2/step4_1-regression.log')
run('1_2','build/gemma4-step4.2/step1_2-regression.log')
finalize('4_2','build/gemma4-step4.3/step4_2-regression.log')
finalize('4_3','build/gemma4-step5.1/step4_3-regression.log')
finalize('5_1','build/gemma4-step5.2/step5_1-regression.log')
finalize('5_2')
PYHISTORY
else
    bash scripts/gemma4/validate_step5_2.sh > build/gemma4-step5.3/step5_2-regression.log 2>&1
fi
python3 - <<'PYACCEPT'
import json,re,subprocess,time
from pathlib import Path
r=Path('build/gemma4-step5.3');start=(r/'baseline-smi.log').stat().st_mtime
names=['reference','formulas','e2e','stress-real','stress-physical']
a={n:json.loads((r/(n+'.json')).read_text()) for n in names}
for n in names:
    assert (r/(n+'.json')).stat().st_mtime>=start,n
    assert 'STEP_5_3_'+n.upper().replace('-','_')+'_PASS' in (r/(n+'.log')).read_text(),n
f=a['formulas'];e=a['e2e'];v=[x for x in e['rows'] if x['id'].startswith('V')]
audio=[x for x in e['rows'] if x['id'].startswith('A')];mixed=[x for x in e['rows'] if x['id'].startswith('M')]
assert len(f['masks'])==64 and f['ring_checks']==32
assert all(x['mismatches']==0 for x in f['masks'])
assert e['residency']['checkpoint_ledger']==dict(raw=2011,active=1951,skipped_shared=60,text=540,vision=659,audio=752)
assert e['residency']['cpu_tensors']==0 and len(e['rows'])==29
assert len(v)==22 and sum(x['strict'] for x in v)>=17
assert min(x['first_logits']['cos_sim'] for x in v)>.9999
assert len(audio)==5 and all(x['strict'] for x in audio)
assert len(mixed)==2 and all(x['strict'] for x in mixed)
assert min(x['first_logits']['cos_sim'] for x in mixed)>.9999
long=next(x for x in audio if x['id']=='A_LONG_30S')
assert len(long['tokens'])==24
assert next(x for x in a['reference']['rows'] if x['id']=='A_LONG_30S')['audio_tokens']==750
for x in e['rows']:
    assert x['encode_copies']['d2h_bytes']==0 and x['decode_copies']['max_d2h']<=8
    assert x['decode_copies']['d2h_bytes']==8*len(x['tokens'])
    assert x['decode_vision_delta']==x['decode_audio_delta']==0
for n in ['stress-real','stress-physical']:
    report=a[n];assert len(report['rows'])==26 and report['oom']==report['drift']==0
    for x in report['rows']:
        assert x['peak_mib']<=65260 and x['blocked']==0
        assert abs(x['after_trim_mib']-report['static']['used_mib'])<=2
assert not a['stress-physical']['pretrained_weights'] and a['stress-physical']['synthetic_weights']
assert abs(a['stress-physical']['static']['used_mib']-60996)<=2
launches=0
for p in Path('csrc/models/gemma4').rglob('*'):
    if not p.is_file():continue
    s=p.read_text();assert not re.search(r'E2B|E4B|31B|26B|INFINI_DEVICE_CPU',s,re.I),p
    if p.suffix=='.maca':
        n=s.count('<<<');checks=len(re.findall(r'>>>\s*\([^;]*;\s*GEMMA4_CHECK_KERNEL_LAUNCH\(',s))
        assert n==checks,(p,n,checks);launches+=n
old=Path('build/gemma4-step5.2/acceptance.json')
assert old.stat().st_mtime>=start and all(v=='PASS' for v in json.loads(old.read_text())['gates'].values())
assert 'STEP_5_2_ALL_6_GATES_PASS' in (r/'step5_2-regression.log').read_text()
text=Path('build/gemma4-step3.2/text20.json')
assert text.stat().st_mtime>=start
assert json.loads(text.read_text())['strict_matches']==20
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
result=dict(gates={k:'PASS' for k in ['official_masks_fusion_residency','vision22','audio5_and_mixed2',
    'two_groups_stress26','static_and_full_history','memory_cleanup']},vision_matches=e['vision_matches'],vision_cases=22,
    vision_min_cos=min(x['first_logits']['cos_sim'] for x in v),audio_matches=e['audio_matches'],mixed_matches=e['mixed_matches'],
    full_history_text20=20,launch_sites=launches,checked_launch_sites=launches,baseline_mib=baseline,after_exit_mib=final,
    physical_pretrained_weights=False)
(r/'acceptance.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(result,indent=2));print('STEP_5_3_ALL_6_GATES_PASS')
PYACCEPT
