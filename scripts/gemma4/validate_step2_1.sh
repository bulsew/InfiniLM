#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
mkdir -p build/gemma4-step2.1
mx-smi > build/gemma4-step2.1/validation-baseline-smi.log
bash scripts/gemma4/build_step2_1_bridge.sh > build/gemma4-step2.1/bridge-validation-build.log 2>&1
env LD_PRELOAD="$PWD/build/gemma4-step2.1/libstep21_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python3 -u tests/gemma4/test_step2_1_infiniops_fixes.py \
    --output-json build/gemma4-step2.1/after.json > build/gemma4-step2.1/after.log 2>&1
bash scripts/gemma4/validate_step1_1.sh > build/gemma4-step2.1/step1_1-regression.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
import re
import subprocess
import time

root=Path('build/gemma4-step2.1')
operator=json.loads((root/'after.json').read_text())
assert not operator['failures'],operator['failures']
assert operator['cast_metax_slots']>=1
assert operator['cast_copy_guard']['active'] and operator['cast_copy_guard']['device_to_host']==0
assert 'STEP_1_1_ALL_GATES_PASS' in (root/'step1_1-regression.log').read_text()
assert not subprocess.check_output(['git','-C','third_party/InfiniCore','status','--porcelain'],text=True).strip()
subprocess.run(['git','submodule','foreach','--recursive','test -z "$(git status --porcelain)"'],check=True)
pattern=r'(\d+)\s*/\s*(\d+)\s*MiB'
baseline=int(re.search(pattern,(root/'validation-baseline-smi.log').read_text()).group(1))
original=baseline
original_record=root/'baseline-smi.log'
if original_record.exists():
    original=int(re.search(pattern,original_record.read_text()).group(1))
assert abs(baseline-original)<=2,(original,baseline)
deadline=time.monotonic()+15
while True:
    smi=subprocess.check_output(['mx-smi'],text=True)
    final=int(re.search(pattern,smi).group(1))
    if abs(final-original)<=2 or time.monotonic()>=deadline:break
    time.sleep(.5)
assert abs(final-original)<=2,(original,final)
report=dict(gates={k:'PASS' for k in ['softmax_and_attention','gemm_fp32_accumulation','device_cast_no_cpu_fallback','step1_1_regression_and_clean_submodules','gpu_memory_cleanup']},
            baseline_mib=original,after_exit_mib=final,delta_mib=abs(final-original),
            softmax=operator['softmax'],attention=operator['attention'],gemm=operator['gemm'],
            cast_copy_guard=operator['cast_copy_guard'],roundtrip=operator['roundtrip'])
(root/'acceptance.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2));print(smi);print('STEP_2_1_ALL_5_GATES_PASS')
PY
