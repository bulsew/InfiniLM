#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/gemma4/env_setup.sh
ABI_FLAG=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
[[ "$ABI_FLAG" == 1 ]] || { echo "Expected PyTorch ABI=1, got $ABI_FLAG" >&2; exit 1; }
export INFINI_RT_ROOT="$INFINI_ROOT"
ops_source=third_party/InfiniCore/submodules/InfiniOps
applied_patches=()
cleanup_gemma4_patches() {
    local i
    for ((i=${#applied_patches[@]}-1; i>=0; --i)); do
        git -C "$ops_source" apply --reverse "${applied_patches[i]}"
    done
}
trap cleanup_gemma4_patches EXIT
for name in infiniops-aten-constant-pad.patch infiniops-optional-api.patch infiniops-local-fixes.patch; do
    patch_file="$PWD/scripts/gemma4/patches/$name"
    if git -C "$ops_source" apply --reverse --check "$patch_file" 2>/dev/null; then
        continue
    fi
    git -C "$ops_source" apply --check "$patch_file"
    git -C "$ops_source" apply "$patch_file"
    applied_patches+=("$patch_file")
done
# Keep availability queries for APIs referenced by the multi-backend LM.
# Operators without a provider still have an empty dispatch table.
export INFINI_OPS_DECLARE_ONLY=$(python3 - <<'PY'
import importlib.util
from pathlib import Path
import re
source = Path("third_party/InfiniCore/submodules/InfiniOps")
spec = importlib.util.spec_from_file_location("gemma4_wrappers", source / "scripts/generate_wrappers.py")
module = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = module
spec.loader.exec_module(module)
references = set()
for p in Path("csrc").rglob("*"):
    if p.suffix in {".h", ".hpp", ".cc", ".cpp", ".maca"}:
        references.update(re.findall(r"infini::ops::([A-Z][A-Za-z0-9_]*)", p.read_text()))
print(",".join(sorted(p.stem for p in (source / "src/base").glob("*.h")
                      if module._op_class_name(p.stem) in references)))
PY
)
build_root="$PWD/build/gemma4-step1.1"
mkdir -p "$build_root"
printf '%s\n' "$INFINI_OPS_DECLARE_ONLY" > "$build_root/public-api-selection.log"
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$INFINI_ROOT"
        -DCMAKE_INSTALL_LIBDIR=lib "-DCMAKE_PREFIX_PATH=$INFINI_ROOT"
        "-DCMAKE_C_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=$ABI_FLAG"
        "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=$ABI_FLAG"
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DWITH_METAX=ON -DWITH_CPU=ON
        -DAUTO_DETECT_DEVICES=OFF)
for component in InfiniRT InfiniOps InfiniCCL; do
    extra=()
    case "$component" in
        InfiniOps) extra=("-DINFINI_RT_ROOT=$INFINI_ROOT" -DGENERATE_PYTHON_BINDINGS=OFF
                         -DWITH_TORCH=ON -DINFINI_OPS_TORCH_OPS=pad
                         "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--push-state,--no-as-needed $MACA_PATH/mxgpu_llvm/lib/libomp.so -Wl,--pop-state"
                         "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=$ABI_FLAG -I$MACA_PATH/tools/cu-bridge/include") ;;
        InfiniCCL) extra=(-DWITH_MCCL=ON -DAUTO_DETECT_BACKENDS=OFF) ;;
    esac
    cmake -S "third_party/InfiniCore/submodules/$component" -B "$build_root/$component" "${common[@]}" "${extra[@]}"
    case "$component" in
        InfiniRT) native_target=infinirt ;;
        InfiniOps) native_target=infiniops ;;
        InfiniCCL) native_target=infiniccl ;;
    esac
    cmake --build "$build_root/$component" --target "$native_target" -j "${GEMMA4_BUILD_JOBS:-8}"
    cmake --install "$build_root/$component"
done
find "$INFINI_ROOT/lib" -maxdepth 1 -name '*.so*' -printf '%f\n' | sort
