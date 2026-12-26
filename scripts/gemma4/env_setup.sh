#!/usr/bin/env bash
# Load with: source /data/InfiniLM/scripts/gemma4/env_setup.sh
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use source scripts/gemma4/env_setup.sh in Bash.' >&2
    exit 2
fi

for _gemma4_file in /opt/conda/etc/profile.d/conda.sh /data/.venvs/gemma4/bin/activate /opt/maca/mxgpu_llvm/bin/mxcc; do
    if [[ ! -r "$_gemma4_file" ]]; then
        echo "Missing environment file: $_gemma4_file" >&2
        unset _gemma4_file
        return 1
    fi
done
unset _gemma4_file
if [[ -n ${VIRTUAL_ENV:-} ]] && declare -F deactivate >/dev/null; then
    deactivate
fi
source /opt/conda/etc/profile.d/conda.sh || return 1
conda activate base || return 1
source /data/.venvs/gemma4/bin/activate || return 1

export INFINI_ROOT=/data/.infini
export GEMMA4_E2B_DIR=/data/models/gemma-4-E2B-it
# Use the MACA paths provided by this image without sourcing interactive shell settings.
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH="$MACA_PATH/mxgpu_llvm/bin"
_gemma4_prepend() {
    local name=$1 dir=$2
    case ":${!name-}:" in
        *":$dir:"*) ;;
        *) export "$name=$dir${!name:+:${!name}}" ;;
    esac
}
for _gemma4_dir in /opt/mxdriver/bin "$MACA_PATH/ucx/bin" "$MACA_PATH/ompi/bin" "$MACA_CLANG_PATH"; do
    _gemma4_prepend PATH "$_gemma4_dir"
done
# InfiniOps' ATen Pad provider uses the image's existing PyTorch libraries.
_gemma4_torch_site=/opt/conda/lib/python3.12/site-packages
for _gemma4_dir in "$_gemma4_torch_site/torch.libs" "$_gemma4_torch_site/torch/lib"; do
    if [[ -d "$_gemma4_dir" ]]; then
        _gemma4_prepend LD_LIBRARY_PATH "$_gemma4_dir"
    fi
done
unset _gemma4_torch_site
for _gemma4_dir in /opt/mxdriver/lib "$MACA_PATH/ucx/lib" "$MACA_PATH/ompi/lib" "$MACA_PATH/lib" "$INFINI_ROOT/lib64" "$INFINI_ROOT/lib"; do
    _gemma4_prepend LD_LIBRARY_PATH "$_gemma4_dir"
done
_gemma4_prepend LIBRARY_PATH /opt/mxdriver/lib
# Keep the coherent project prefix before SDK and package-local libraries,
# including when this script is sourced repeatedly.
_gemma4_ld_rest=""
IFS=: read -r -a _gemma4_ld_parts <<< "${LD_LIBRARY_PATH:-}"
for _gemma4_dir in "${_gemma4_ld_parts[@]}"; do
    if [[ -n "$_gemma4_dir" && "$_gemma4_dir" != "$INFINI_ROOT/lib" ]]; then
        _gemma4_ld_rest+="${_gemma4_ld_rest:+:}$_gemma4_dir"
    fi
done
export LD_LIBRARY_PATH="$INFINI_ROOT/lib${_gemma4_ld_rest:+:$_gemma4_ld_rest}"
unset _gemma4_dir _gemma4_ld_rest _gemma4_ld_parts
unset -f _gemma4_prepend
