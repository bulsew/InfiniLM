#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
mkdir -p build/gemma4-step4.2
mx-smi > build/gemma4-step4.2/baseline-smi.log
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step4.2/validation-build.log 2>&1
g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" \
    tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step4.2/libcache_copy_guard.so
env LD_PRELOAD="$PWD/build/gemma4-step4.2/libcache_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python3 -u tests/gemma4/test_step4_2_chunked_attention_boundaries.py > build/gemma4-step4.2/attention.log 2>&1
# The nested validator runs 3.2, 3.1, 2.2, 2.1, 1.1; 1.2 is independent.
bash scripts/gemma4/validate_step4_1.sh > build/gemma4-step4.2/step4_1-regression.log 2>&1
bash scripts/gemma4/validate_step1_2.sh > build/gemma4-step4.2/step1_2-regression.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
import re
import subprocess
import time

root=Path('build/gemma4-step4.2')
ops=json.loads((root/'ops.json').read_text());model=json.loads((root/'model.json').read_text())
source=json.loads((root/'source_audit.json').read_text())
text=(root/'attention.log').read_text()
assert 'STEP_4_2_OPS_PASS' in text and 'STEP_4_2_MODEL_PASS' in text
assert len(ops['large'])==2 and len(ops['boundaries'])==64 and len(ops['decode'])==2
assert [c['window'] for c in ops['large']]==[0,1024]
assert all(c['full_workspace_bytes']==2147483648 and c['materialized_bitwise_equal'] for c in ops['large'])
assert all(r['audit']['peak_workspace_bytes']==268435456 and r['cos_sim']>.99999 and r['finite'] for r in ops['large'])
assert all(r['bitwise_equal'] and r['chunk_max_abs']==0 and r['cos_sim']>.99999 and r['finite'] for r in ops['boundaries'])
assert len(model['cases'])==8 and all(r['exact_token_match'] for r in model['cases'])
assert all(r['copy_audit']['max_d2h']==8 for r in model['cases'])
assert source['cpu_matches']==source['model_name_matches']==0 and source['launch_sites']==source['checked_launch_sites']
markers={'1_1':'STEP_1_1_ALL_GATES_PASS','2_1':'STEP_2_1_ALL_5_GATES_PASS',
         '2_2':'STEP_2_2_ALL_5_GATES_PASS','3_1':'STEP_3_1_ALL_5_GATES_PASS',
         '3_2':'STEP_3_2_ALL_5_GATES_PASS','4_1':'STEP_4_1_ALL_6_GATES_PASS'}
for step,marker in markers.items():
    src=root/f'step{step}-regression.log' if step=='4_1' else Path('build/gemma4-step4.1')/f'step{step}-regression.log'
    assert src.stat().st_mtime >= (root/'baseline-smi.log').stat().st_mtime,step
    assert marker in src.read_text(),step
    if step!='4_1': (root/f'step{step}-regression.log').write_text(src.read_text())
assert 'STEP_1_2' in (root/'step1_2-regression.log').read_text()
history=json.loads(Path('build/gemma4-step3.2/acceptance.json').read_text())
assert history['strict_matches']==20
subprocess.run(['git','submodule','foreach','--recursive','test -z "$(git status --porcelain)"'],check=True)
pattern=r'(\d+)\s*/\s*(\d+)\s*MiB'
baseline=int(re.search(pattern,(root/'baseline-smi.log').read_text()).group(1));assert abs(baseline-860)<=2
deadline=time.monotonic()+15
while True:
    smi=subprocess.check_output(['mx-smi'],text=True);final=int(re.search(pattern,smi).group(1))
    if abs(final-baseline)<=2 and abs(final-860)<=2 or time.monotonic()>=deadline:break
    time.sleep(.5)
assert abs(final-baseline)<=2 and abs(final-860)<=2,(baseline,final)
result=dict(gates={k:'PASS' for k in ['workspace_4k','chunk_bitwise_equivalence','eight_hf_boundaries',
    'static_and_checked_launch_and_copy','all_history_and_submodules','memory_cleanup']},
    large=ops['large'],boundaries=ops['boundaries'],decode=ops['decode'],hf_cases=model['cases'],
    source_audit=source,text20_matches=history['strict_matches'],baseline_mib=baseline,after_exit_mib=final,delta_mib=abs(final-baseline))
(root/'acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
(root/'after-smi.log').write_text(smi)
print(json.dumps(dict(gates=result['gates'],baseline_mib=baseline,after_exit_mib=final),indent=2))
print('STEP_4_2_ALL_6_GATES_PASS')
PY
