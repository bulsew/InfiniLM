#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# Used by PyTorch before its first GPU allocation. Eager passed the E2B
# repeatability check. SDPA is still available through dump_hf_golden.py.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p build/gemma4-step1.2
mx-smi > build/gemma4-step1.2/baseline.log
python3 tests/gemma4/test_step1_2_tools.py
python3 scripts/gemma4/audit_weights_and_configs.py --model-path "$GEMMA4_E2B_DIR" --assert-e2b \
    --output-json build/gemma4-step1.2/audit.json > build/gemma4-step1.2/audit.log
python3 scripts/gemma4/verify_hf_formulas.py --model-path "$GEMMA4_E2B_DIR" \
    --output-json build/gemma4-step1.2/formulas.json > build/gemma4-step1.2/formulas.log
python3 scripts/gemma4/build_deterministic_benchmarks.py --manifest build/gemma4-step1.2/bench1.json
python3 scripts/gemma4/build_deterministic_benchmarks.py --manifest build/gemma4-step1.2/bench2.json
cmp build/gemma4-step1.2/bench1.json build/gemma4-step1.2/bench2.json
python3 -u scripts/gemma4/dump_hf_golden.py --model-path "$GEMMA4_E2B_DIR" \
    --output-dir artifacts/gemma4_golden/E2B --attn-implementation eager --dtype bfloat16 \
    > build/gemma4-step1.2/golden1.log 2>&1
python3 -u scripts/gemma4/dump_hf_golden.py --model-path "$GEMMA4_E2B_DIR" \
    --output-dir artifacts/gemma4_golden/E2B_repeat --attn-implementation eager --dtype bfloat16 \
    > build/gemma4-step1.2/golden2.log 2>&1
python3 scripts/gemma4/validate_step1_2.py --first artifacts/gemma4_golden/E2B \
    --second artifacts/gemma4_golden/E2B_repeat --baseline build/gemma4-step1.2/baseline.log
