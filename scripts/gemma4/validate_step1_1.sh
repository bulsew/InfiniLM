#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
export INFINILM_CXX11_ABI=1
export PYBIND11_INCLUDE=$(python3 -c 'import pybind11; print(pybind11.get_include())')
export PYTHON_INCLUDE_DIR=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
if [[ "$(id -u)" == 0 ]]; then export XMAKE_ROOT=y; fi
python3 - <<'PY'
import json
from pathlib import Path
import subprocess
import torch

assert torch.__version__ == "2.10.0+metax3.10.2.6"
assert torch._C._GLIBCXX_USE_CXX11_ABI
print("torch", torch.__version__, torch.__file__, "ABI=1")
for component in ("InfiniRT", "InfiniOps", "InfiniCCL"):
    file = Path("build/gemma4-step1.1") / component / "compile_commands.json"
    commands = json.loads(file.read_text())
    bad = [c["file"] for c in commands if "-D_GLIBCXX_USE_CXX11_ABI=1" not in c["command"]]
    assert not bad, bad
    print(component, "compile_entries", len(commands), "ABI1_missing", len(bad))
assert not subprocess.check_output(["git", "-C", "third_party/InfiniCore", "status", "--porcelain"]).strip()
PY
python3 -m pip check
xmake build -j "${GEMMA4_BUILD_JOBS:-8}" test_gemma4_pad
xmake run test_gemma4_pad
python3 tests/gemma4/test_step1_1_env_probe.py
