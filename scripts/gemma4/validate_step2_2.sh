#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
mkdir -p build/gemma4-step2.2
mx-smi > build/gemma4-step2.2/validation-baseline-smi.log
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step2.2/validation-build.log 2>&1
bash scripts/gemma4/build_step2_1_bridge.sh > build/gemma4-step2.2/copy-guard-build.log 2>&1
env LD_PRELOAD="$PWD/build/gemma4-step2.1/libstep21_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    python3 -u tests/gemma4/test_step2_2_common_kernels.py \
    --output-json build/gemma4-step2.2/operators.json > build/gemma4-step2.2/operators.log 2>&1
bash scripts/gemma4/validate_step1_1.sh > build/gemma4-step2.2/step1_1-regression.log 2>&1
bash scripts/gemma4/validate_step2_1.sh > build/gemma4-step2.2/step2_1-regression.log 2>&1
python3 - <<'PY'
import json
from pathlib import Path
import re
import subprocess
import time

root = Path('build/gemma4-step2.2')
report = json.loads((root / 'operators.json').read_text())
assert not report['failures'], report['failures']
assert report['copy_guard']['device_to_host'] == 0
assert report['copy_guard']['host_to_device'] == 0
assert 'STEP_1_1_ALL_GATES_PASS' in (root / 'step1_1-regression.log').read_text()
assert 'STEP_2_1_ALL_5_GATES_PASS' in (root / 'step2_1-regression.log').read_text()
subprocess.run(['git', 'submodule', 'foreach', '--recursive', 'test -z "$(git status --porcelain)"'], check=True)
pattern = r'(\d+)\s*/\s*(\d+)\s*MiB'
baseline = int(re.search(pattern, (root / 'validation-baseline-smi.log').read_text()).group(1))
assert abs(baseline - 860) <= 2, baseline
deadline = time.monotonic() + 15
while True:
    smi = subprocess.check_output(['mx-smi'], text=True)
    final = int(re.search(pattern, smi).group(1))
    if abs(final - baseline) <= 2 and abs(final - 860) <= 2 or time.monotonic() >= deadline:
        break
    time.sleep(.5)
assert abs(final - baseline) <= 2 and abs(final - 860) <= 2, (baseline, final)
result = dict(gates={name: 'PASS' for name in ['device_0d_clamp', 'scaled_embedding',
    'rmsnorm_and_softcap', 'checked_launches_and_no_cpu_fallback', 'regressions_and_vram_cleanup']},
    baseline_mib=baseline, after_exit_mib=final, delta_mib=abs(final-baseline),
    comparisons=report['comparisons'], replay=report['replay'], copy_guard=report['copy_guard'],
    checked_launches=report['checked_launches'], invalid_parameter_errors=report['invalid_parameter_errors'])
(root / 'acceptance.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
(root / 'after-smi.log').write_text(smi)
print(json.dumps(result, indent=2, ensure_ascii=False))
print(smi)
print('STEP_2_2_ALL_5_GATES_PASS')
PY
