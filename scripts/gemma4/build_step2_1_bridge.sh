#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
mkdir -p build/gemma4-step2.1
g++ -shared -fPIC -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$INFINI_ROOT/include" -I"$MACA_PATH/include" \
    tests/gemma4/infiniops_test_bridge.cpp \
    -L"$INFINI_ROOT/lib" -L"$MACA_PATH/lib" \
    -linfiniops -linfinirt -lmcruntime -ldl -Wl,--no-undefined \
    -Wl,-rpath,"$INFINI_ROOT/lib" \
    -o build/gemma4-step2.1/libstep21_bridge.so
g++ -shared -fPIC -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$MACA_PATH/include" tests/gemma4/metax_copy_guard.cpp -ldl \
    -o build/gemma4-step2.1/libstep21_copy_guard.so
