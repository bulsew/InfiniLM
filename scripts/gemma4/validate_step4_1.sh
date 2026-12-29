#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
mkdir -p build/gemma4-step4.1
mx-smi > build/gemma4-step4.1/baseline-smi.log
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step4.1/validation-build.log 2>&1
g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" \
    tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step4.1/libcache_copy_guard.so
env LD_PRELOAD="$PWD/build/gemma4-step4.1/libcache_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python3 -u tests/gemma4/test_step4_1_ring_and_shared_kv.py > build/gemma4-step4.1/cache.log 2>&1
# Step 3.2 actually invokes all four earlier acceptance entries. Validate their
# fresh logs below instead of executing the same nested suites twice.
bash scripts/gemma4/validate_step3_2.sh > build/gemma4-step4.1/step3_2-regression.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
import re
import subprocess
import time

root=Path('build/gemma4-step4.1')
report=json.loads((root/'cache.json').read_text())
assert 'STEP_4_1_CACHE_GATES_PASS' in (root/'cache.log').read_text()
assert len(report['ledgers'])==4 and len(report['paired_cases'])==6
assert all(c['bitwise_equal'] and c['max_abs']==0 and c['compared_logit_rows']==65 for c in report['paired_cases'])
assert all(c['prefill_transient_bytes_after_prefill']==0 and c['final_cache_audit']['prefill_transient_bytes']==0 for c in report['paired_cases'])
assert len(report['hf_spot_checks'])==3 and all(c['exact_token_match'] for c in report['hf_spot_checks'])
assert report['hot_decode_copy_audit']['max_d2h']==8
markers={'1_1':'STEP_1_1_ALL_GATES_PASS','2_1':'STEP_2_1_ALL_5_GATES_PASS','2_2':'STEP_2_2_ALL_5_GATES_PASS','3_1':'STEP_3_1_ALL_5_GATES_PASS'}
for step,marker in markers.items():
    source=Path('build/gemma4-step3.2')/f'step{step}-regression.log'
    assert source.stat().st_mtime>=(root/'baseline-smi.log').stat().st_mtime
    text=source.read_text();assert marker in text,step
    (root/f'step{step}-regression.log').write_text(text)
assert 'STEP_3_2_ALL_5_GATES_PASS' in (root/'step3_2-regression.log').read_text()
previous=json.loads(Path('build/gemma4-step3.2/acceptance.json').read_text())
assert previous['strict_matches']==20
subprocess.run(['git','submodule','foreach','--recursive','test -z "$(git status --porcelain)"'],check=True)
pattern=r'(\d+)\s*/\s*(\d+)\s*MiB'
baseline=int(re.search(pattern,(root/'baseline-smi.log').read_text()).group(1));assert abs(baseline-860)<=2
deadline=time.monotonic()+15
while True:
    smi=subprocess.check_output(['mx-smi'],text=True);final=int(re.search(pattern,smi).group(1))
    if (abs(final-baseline)<=2 and abs(final-860)<=2) or time.monotonic()>=deadline:break
    time.sleep(.5)
assert abs(final-baseline)<=2 and abs(final-860)<=2,(baseline,final)
result=dict(gates={name:'PASS' for name in ['official_window_boundary','four_model_physical_ledger','ring_wrap_and_transient_prefill',
    'checked_launches_and_copy_contract','all_historical_regressions_and_submodules','memory_cleanup']},
    boundary=report['boundary'],ledgers=report['ledgers'],kernel_boundaries=report['kernel_boundaries'],
    paired_cases=report['paired_cases'],hf_spot_checks=report['hf_spot_checks'],hot_decode_copy_audit=report['hot_decode_copy_audit'],
    source_audit=report['source_audit'],historical_text20_matches=previous['strict_matches'],baseline_mib=baseline,after_exit_mib=final,delta_mib=abs(final-baseline))
(root/'acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');(root/'after-smi.log').write_text(smi)
print(json.dumps({k:v for k,v in result.items() if k not in ['paired_cases','ledgers','boundary']},indent=2));print(smi)
print('STEP_4_1_ALL_6_GATES_PASS')
PY
