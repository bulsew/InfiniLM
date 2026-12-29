#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
mkdir -p build/gemma4-step4.3
mx-smi > build/gemma4-step4.3/baseline-smi.log
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step4.3/validation-build.log 2>&1
g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" \
    tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step4.3/libcache_copy_guard.so
python3 -u tests/gemma4/test_step4_3_engine_memory.py > build/gemma4-step4.3/engine.log 2>&1
env LD_PRELOAD="$PWD/build/gemma4-step4.3/libcache_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python3 -u tests/gemma4/test_step4_3_31b_vram_stress26.py > build/gemma4-step4.3/stress.log 2>&1
# This entry actually runs every earlier acceptance suite, including 1.2.
bash scripts/gemma4/validate_step4_2.sh > build/gemma4-step4.3/step4_2-regression.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
import re
import subprocess
import time

root=Path('build/gemma4-step4.3')
pool=json.loads((root/'pool.json').read_text());real=json.loads((root/'e2b.json').read_text())
large=json.loads((root/'placeholder.json').read_text());engine=json.loads((root/'engine.json').read_text())
assert 'STEP_4_3_ENGINE_MEMORY_PASS' in (root/'engine.log').read_text()
assert 'STEP_4_3_STRESS_PASS' in (root/'stress.log').read_text()
assert pool['cached']['in_use_blocks']==0 and pool['cached']['cached_free_bytes']>0
assert pool['trimmed']['cached_free_bytes']==pool['trimmed']['cached_free_blocks']==0
assert abs(pool['before']['used_mib']-pool['after']['used_mib'])<=2
assert abs(pool['before']['sdk']['free_bytes']-pool['after']['sdk']['free_bytes'])<=2*1024**2
for report in [real,large]:
    assert len(report['rounds'])==26
    assert report['same_median_ms']<.3 and report['same_max_ms']<.3
    for r in report['rounds']:
        assert r['same_capacity']['driver_malloc_delta']==r['same_capacity']['driver_free_delta']==0
        assert r['same_capacity']['observed_driver_calls']['allocs']==r['same_capacity']['observed_driver_calls']['frees']==0
        assert abs(r['after_trim']['used_mib']-report['static']['used_mib'])<=2
        assert r['after_trim']['reset']['after_trim_pool']['cached_free_bytes']==0
        if r['old_capacity']==2048 and r['capacity']==16:assert r['trim_ms']<5
assert all(r['generated']==real['reference']['expected'] for r in real['rounds'])
assert real['post_stress_generated']==real['reference']['expected']
assert all(r['peak']['used_mib']<=65260 for r in large['rounds'] if r['capacity']==2048)
assert all(3000<=r['trimmed_mib']<=3950 for r in large['rounds'] if r['old_capacity']==2048 and r['capacity']==16)
assert not large['real_weights_downloaded'] and large['recovery_after_rejection']
assert '[Gemma4Memory]' in large['rejection']['message'] and 'precheck rejected' in large['rejection']['message']
assert large['rejection']['stats']['in_use_bytes']==large['rejection']['stats']['cached_free_bytes']==0
launches=checks=0
for path in Path('csrc/models/gemma4').rglob('*'):
    if not path.is_file():continue
    text=path.read_text()
    assert not re.search(r'E2B|E4B|31B|26B|INFINI_DEVICE_CPU',text,re.I),path
    if path.suffix=='.maca':
        n=text.count('<<<');checked=len(re.findall(r'>>>\s*\([^;]*;\s*GEMMA4_CHECK_KERNEL_LAUNCH\(',text))
        assert n==checked,(path,n,checked)
        launches+=n;checks+=checked
source=dict(model_name_matches=0,cpu_matches=0,launch_sites=launches,checked_launch_sites=checks)
markers={'1_1':'STEP_1_1_ALL_GATES_PASS','1_2':'STEP_1_2_ALL_5_GATES_PASS',
         '2_1':'STEP_2_1_ALL_5_GATES_PASS','2_2':'STEP_2_2_ALL_5_GATES_PASS',
         '3_1':'STEP_3_1_ALL_5_GATES_PASS','3_2':'STEP_3_2_ALL_5_GATES_PASS',
         '4_1':'STEP_4_1_ALL_6_GATES_PASS','4_2':'STEP_4_2_ALL_6_GATES_PASS'}
for step,marker in markers.items():
    p=root/f'step{step}-regression.log' if step=='4_2' else Path('build/gemma4-step4.2')/f'step{step}-regression.log'
    assert p.stat().st_mtime>=(root/'baseline-smi.log').stat().st_mtime,step
    assert marker in p.read_text(),step
    if step!='4_2':(root/f'step{step}-regression.log').write_text(p.read_text())
previous=json.loads(Path('build/gemma4-step4.2/acceptance.json').read_text())
assert previous['text20_matches']==20 and len(previous['hf_cases'])==8 and all(c['exact_token_match'] for c in previous['hf_cases'])
subprocess.run(['git','submodule','foreach','--recursive','test -z "$(git status --porcelain)"'],check=True)
pattern=r'(\d+)\s*/\s*(\d+)\s*MiB'
baseline=int(re.search(pattern,(root/'baseline-smi.log').read_text()).group(1));assert abs(baseline-860)<=2
deadline=time.monotonic()+15
while True:
    smi=subprocess.check_output(['mx-smi'],text=True);final=int(re.search(pattern,smi).group(1))
    if abs(final-baseline)<=2 and abs(final-860)<=2 or time.monotonic()>=deadline:break
    time.sleep(.5)
assert abs(final-baseline)<=2 and abs(final-860)<=2,(baseline,final)
result=dict(gates={k:'PASS' for k in ['pool_trim_precision','real_model_26','physical_placeholder_26_and_rejection',
    'static_and_checked_launch','all_history_and_clean_submodules','memory_cleanup']},
    pool=pool,real=real,placeholder=large,engine=engine,source_audit=source,
    historical_text20=20,historical_long_boundaries=8,baseline_mib=baseline,after_exit_mib=final,delta_mib=abs(final-baseline))
(root/'acceptance.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
(root/'after-smi.log').write_text(smi)
print(json.dumps(dict(gates=result['gates'],baseline_mib=baseline,after_exit_mib=final),indent=2))
print('STEP_4_3_ALL_6_GATES_PASS')
PY
