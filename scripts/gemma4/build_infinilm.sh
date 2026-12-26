#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
ABI_FLAG=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
[[ "$ABI_FLAG" == 1 ]] || { echo "Expected ABI=1" >&2; exit 1; }
export INFINILM_CXX11_ABI="$ABI_FLAG"
export PYBIND11_INCLUDE=$(python3 -c 'import pybind11; print(pybind11.get_include())')
export PYTHON_INCLUDE_DIR=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
if [[ "$(id -u)" == 0 ]]; then export XMAKE_ROOT=y; fi
xmake f -y -m release --cxx11-abi="$ABI_FLAG"
xmake build -v -j "${GEMMA4_BUILD_JOBS:-8}" _infinilm
# Dependencies are already provided by the project environment. pip must not
# resolve or install a different torch build while installing this package.
python3 -m pip install -e . --no-build-isolation --no-deps --disable-pip-version-check
