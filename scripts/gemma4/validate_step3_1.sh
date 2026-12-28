#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
mkdir -p build/gemma4-step3.1
mx-smi > build/gemma4-step3.1/baseline-smi.log
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step3.1/validation-build.log 2>&1
native_status=0
python3 -u tests/gemma4/test_step3_1_layer_specs.py \
    > build/gemma4-step3.1/layer_specs.log 2>&1 || native_status=$?
# Historical checks are independent of checkpoint-presence discrepancies.
bash scripts/gemma4/validate_step1_1.sh > build/gemma4-step3.1/step1_1-regression.log 2>&1
bash scripts/gemma4/validate_step2_1.sh > build/gemma4-step3.1/step2_1-regression.log 2>&1
bash scripts/gemma4/validate_step2_2.sh > build/gemma4-step3.1/step2_2-regression.log 2>&1
GEMMA4_NATIVE_TEST_STATUS="$native_status" python3 - <<'PY'
import json
import os
from pathlib import Path
import re
import subprocess
import time

root = Path('build/gemma4-step3.1')
report = json.loads((root/'layer_specs.json').read_text())
assert report['checked_layers'] == 167 and len(report['models']) == 4
assert not report['failures'], report['failures']
for name, marker in [('step1_1','STEP_1_1_ALL_GATES_PASS'),
                     ('step2_1','STEP_2_1_ALL_5_GATES_PASS'),
                     ('step2_2','STEP_2_2_ALL_5_GATES_PASS')]:
    assert marker in (root/(name+'-regression.log')).read_text(), name
subprocess.run(['git','submodule','foreach','--recursive','test -z "$(git status --porcelain)"'],check=True)
pattern = r'(\d+)\s*/\s*(\d+)\s*MiB'
baseline = int(re.search(pattern,(root/'baseline-smi.log').read_text()).group(1))
assert abs(baseline-860) <= 2, baseline
deadline = time.monotonic()+15
while True:
    smi = subprocess.check_output(['mx-smi'],text=True)
    final = int(re.search(pattern,smi).group(1))
    if (abs(final-baseline)<=2 and abs(final-860)<=2) or time.monotonic()>=deadline: break
    time.sleep(.5)
assert abs(final-baseline)<=2 and abs(final-860)<=2, (baseline,final)
native_status = int(os.environ['GEMMA4_NATIVE_TEST_STATUS'])
physical_pass = report['physical_header']['official_checkpoint_gate'] == 'PASS'
gates = dict(official_167_layer_mapping='PASS', physical_checkpoint='PASS' if physical_pass else 'FAIL',
             no_model_name_or_cpu_fallback='PASS', invalid_configuration_errors='PASS',
             regressions_and_memory_cleanup='PASS')
result = dict(gates=gates, checked_layers=report['checked_layers'], field_assertions=report['field_assertions'],
              native_exit_status=native_status, baseline_mib=baseline, after_exit_mib=final,
              delta_mib=abs(final-baseline), physical_header=report['physical_header'],
              static_scan=report['static_scan'], invalid_configs=report['invalid_configs'])
(root/'acceptance.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
(root/'after-smi.log').write_text(smi)
print(json.dumps({k:v for k,v in result.items() if k not in ['physical_header','invalid_configs']},indent=2))
print(smi)
passed = all(v=='PASS' for v in gates.values()) and native_status==0
print('STEP_3_1_ALL_5_GATES_PASS' if passed else 'STEP_3_1_GATES_INCOMPLETE')
raise SystemExit(0 if passed else 1)
PY
