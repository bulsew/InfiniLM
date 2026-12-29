#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
mkdir -p build/gemma4-step3.2
mx-smi > build/gemma4-step3.2/baseline-smi.log
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step3.2/validation-build.log 2>&1
g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" \
    tests/gemma4/metax_decode_copy_guard.cpp -ldl -o build/gemma4-step3.2/libdecode_copy_guard.so
python3 -u tests/gemma4/test_step3_2_layerwise_dense.py > build/gemma4-step3.2/layerwise.log 2>&1
python3 -u tests/gemma4/test_step3_2_keqv.py > build/gemma4-step3.2/keqv.log 2>&1
env LD_PRELOAD="$PWD/build/gemma4-step3.2/libdecode_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python3 -u tests/gemma4/test_step3_2_text20_strict.py > build/gemma4-step3.2/text20.log 2>&1
python3 - <<'PY'
from pathlib import Path
import json
import re
matches=[];launches=checks=0
for path in Path('csrc/models/gemma4').rglob('*'):
    if not path.is_file():continue
    text=path.read_text()
    if re.search(r'E2B|E4B|31B|26B|INFINI_DEVICE_CPU',text,re.I):matches.append(str(path))
    if path.suffix=='.maca':
        launch=text.count('<<<');checked=len(re.findall(r'>>>\s*\([^;]*;\s*GEMMA4_CHECK_KERNEL_LAUNCH\(',text))
        assert launch==checked,(path,launch,checked)
        launches+=launch;checks+=checked
assert not matches,matches
Path('build/gemma4-step3.2/source_audit.json').write_text(json.dumps(dict(model_name_matches=0,cpu_fallback_matches=0,launch_sites=launches,checked_launch_sites=checks),indent=2)+'\n')
PY
for step in 1_1 2_1 2_2 3_1; do
    bash "scripts/gemma4/validate_step${step}.sh" > "build/gemma4-step3.2/step${step}-regression.log" 2>&1
done
python3 - <<'PY'
import json
from pathlib import Path
import re
import subprocess
import time

root=Path('build/gemma4-step3.2')
layer=json.loads((root/'layerwise.json').read_text());text=json.loads((root/'text20.json').read_text())
branch=json.loads((root/'keqv.json').read_text());source=json.loads((root/'source_audit.json').read_text())
assert 'STEP_3_2_LAYERWISE_PASS' in (root/'layerwise.log').read_text()
assert 'STEP_3_2_TEXT20_PASS' in (root/'text20.log').read_text()
assert len(text['cases'])==20 and text['strict_matches']>=19
assert layer['audit']['cpu_tensors']==0 and layer['audit']['skipped_shared_projections']==40
assert layer['audit']['embedding_ptr']==layer['audit']['lm_head_ptr']
assert branch['cos_sim']>.99999 and branch['factory_weight_slots']>0
for row in text['cases']:
    observed=row['observed_d2h']
    assert observed['max_bytes']==8 and observed['bytes']==len(row['generated'])*8
markers={'1_1':'STEP_1_1_ALL_GATES_PASS','2_1':'STEP_2_1_ALL_5_GATES_PASS',
         '2_2':'STEP_2_2_ALL_5_GATES_PASS','3_1':'STEP_3_1_ALL_5_GATES_PASS'}
for step,marker in markers.items():assert marker in (root/f'step{step}-regression.log').read_text(),step
subprocess.run(['git','submodule','foreach','--recursive','test -z "$(git status --porcelain)"'],check=True)
pattern=r'(\d+)\s*/\s*(\d+)\s*MiB'
baseline=int(re.search(pattern,(root/'baseline-smi.log').read_text()).group(1))
assert abs(baseline-860)<=2,baseline
deadline=time.monotonic()+15
while True:
    smi=subprocess.check_output(['mx-smi'],text=True);final=int(re.search(pattern,smi).group(1))
    if abs(final-baseline)<=2 and abs(final-860)<=2 or time.monotonic()>=deadline:break
    time.sleep(.5)
assert abs(final-baseline)<=2 and abs(final-860)<=2,(baseline,final)
result=dict(gates={name:'PASS' for name in ['weight_residency_no_fallback','layerwise_and_raw_key_branch',
    'strict_text20','historical_regressions_and_submodules','memory_cleanup']},
    weight_audit=layer['audit'],layerwise=layer['comparisons'],first_prediction=layer['first_prediction'],
    reference_prediction=layer['reference_prediction'],raw_key_branch=branch,source_audit=source,
    strict_matches=text['strict_matches'],text20=text['cases'],baseline_mib=baseline,after_exit_mib=final,delta_mib=abs(final-baseline))
(root/'acceptance.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');(root/'after-smi.log').write_text(smi)
print(json.dumps({k:v for k,v in result.items() if k not in ['layerwise','text20']},indent=2));print(smi)
print('STEP_3_2_ALL_5_GATES_PASS')
PY
