#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
export GEMMA4_SYNC_DEBUG=0
mkdir -p build/gemma4-step5.1
mx-smi > build/gemma4-step5.1/baseline-smi.log
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step5.1/validation-build.log 2>&1
g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" \
  tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step5.1/libvision_copy_guard.so
for mode in formulas real synthetic_reference synthetic pressure; do
  env LD_PRELOAD="$PWD/build/gemma4-step5.1/libvision_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python3 -u tests/gemma4/test_step5_1_vision_tower.py --mode "$mode" > "build/gemma4-step5.1/$mode.log" 2>&1
done
# This entry really reruns every historical gate, including 1.2. Do not
# substitute old report files or duplicate GPU tests concurrently.
bash scripts/gemma4/validate_step4_3.sh > build/gemma4-step5.1/step4_3-regression.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
import re
import subprocess
import time
r=Path('build/gemma4-step5.1');start=(r/'baseline-smi.log').stat().st_mtime
data={name:json.loads((r/(name+'.json')).read_text()) for name in ['formulas','real','synthetic','pressure']}
assert len(data['formulas']['configs'])==4
assert all(x['matched_fields']==20 for x in data['formulas']['configs'])
assert all(x['max_abs']==0.0 and x['positions']==4096 for x in data['formulas']['rotary'])
assert data['synthetic']['execution_sync_debug']=='0'
for mode in ['formulas','real','synthetic','pressure']:
    assert (r/(mode+'.json')).stat().st_mtime>=start,mode
    assert 'STEP_5_1_'+mode.upper()+'_PASS' in (r/(mode+'.log')).read_text(),mode
real=data['real']['rows'];synthetic=data['synthetic']['rows'];pressure=data['pressure']
assert (r/'real-reference.log').stat().st_mtime>=start
assert (r/'real-reference.safetensors').stat().st_mtime>=start
assert 'STEP_5_1_REAL_REFERENCE_PASS 23' in (r/'real-reference.log').read_text()
assert len(real)==23 and all(x['reference_process_isolated'] for x in real)
assert len({Path(x['image']).name for x in real})==22
assert {x['budget'] for x in real}=={70,140,280,560,1120}
assert any(x['case']=='V12' and x['features']['shape'][0]==1008 for x in real)
assert {f'V{x:02}' for x in range(15,19)}<={x['case'] for x in real}
assert data['synthetic']['weight_sha256']==data['synthetic']['reference']['weight_sha256']
assert data['synthetic']['attention_copy_guard']['d2h_bytes']==0
assert len(synthetic)==15 and all(x['audit']['weights']['cpu_tensors']==0 for x in real+synthetic)
assert all(x['audit']['peak_total_attention_workspace_bytes']<150*1024**2 for x in real+synthetic)
assert all(x['features']['cos_sim']>.9999 and x['tower']['cos_sim']>.9999 for x in real+synthetic)
assert all(x['copy_guard']['d2h_bytes']==0 for x in real+synthetic+[pressure])
assert pressure['patches']==10080 and pressure['audit']['peak_total_attention_workspace_bytes']<150*1024**2
assert pressure['peak_used_mib']<65260 and pressure['blocked']==pressure['oom']==0
assert abs(pressure['static']['used_mib']-60996)<=2 and pressure['capacity']==2048
assert abs(pressure['after']['used_mib']-pressure['baseline']['used_mib'])<=2
assert abs(pressure['after']['sdk']['free_bytes']-pressure['baseline']['sdk']['free_bytes'])<=2*1024**2
launches=0
for path in Path('csrc/models/gemma4').rglob('*'):
    if not path.is_file():continue
    text=path.read_text();assert not re.search('E2B|E4B|31B|26B|INFINI_DEVICE_CPU',text,re.I),path
    if path.suffix=='.maca':
        n=text.count('<<<');checks=len(re.findall(r'>>>\s*\([^;]*;\s*GEMMA4_CHECK_KERNEL_LAUNCH\(',text))
        assert n==checks,(path,n,checks);launches+=n
assert 'STEP_4_3_ALL_6_GATES_PASS' in (r/'step4_3-regression.log').read_text()
historical=Path('build/gemma4-step4.3/acceptance.json');assert historical.stat().st_mtime>=start
old=json.loads(historical.read_text());assert all(v=='PASS' for v in old['gates'].values())
subprocess.run(['git','submodule','foreach','--recursive','test -z "$(git status --porcelain)"'],check=True)
assert not subprocess.check_output(['git','-C','third_party/InfiniCore','status','--porcelain'],text=True).strip()
baseline=int(re.search(r'(\d+)\s*/\s*\d+\s*MiB',(r/'baseline-smi.log').read_text()).group(1))
deadline=time.monotonic()+15
while True:
    raw=subprocess.check_output(['mx-smi'],text=True);final=int(re.search(r'(\d+)\s*/\s*\d+\s*MiB',raw).group(1))
    if abs(final-860)<=2 and abs(final-baseline)<=2 or time.monotonic()>=deadline:break
    time.sleep(.5)
assert abs(final-860)<=2 and abs(final-baseline)<=2,(baseline,final)
(r/'after-smi.log').write_text(raw)
result=dict(gates={x:'PASS' for x in ['official_formulas_and_configs','pretrained_vision','synthetic_and_physical',
    'static_and_checked_launch','all_history_and_clean_submodules','memory_cleanup']},real_unique=len(real),
    real_min_cos=min(x['features']['cos_sim'] for x in real),synthetic_min_cos=min(x['features']['cos_sim'] for x in synthetic),
    launch_sites=launches,checked_launch_sites=launches,baseline_mib=baseline,after_exit_mib=final,
    workspace_peak_bytes=pressure['audit']['peak_total_attention_workspace_bytes'],score_workspace_peak_bytes=pressure['audit']['peak_workspace_bytes'],board_peak_mib=pressure['peak_used_mib'])
(r/'acceptance.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(result,indent=2));print('STEP_5_1_ALL_6_GATES_PASS')
PY
