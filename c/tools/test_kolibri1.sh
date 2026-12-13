#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -f $1 ]]; then
    echo "Usage: bash c/tools/test_kolibri1.sh /path/to/model.gguf" >&2
    exit 2
fi

model=$(cd -- "$(dirname -- "$1")" && pwd -P)/$(basename -- "$1")
c_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
work=$(mktemp -d "${TMPDIR:-/tmp}/kolibri-test.XXXXXXXX")
exe=
case "${OSTYPE:-}" in
    msys*|mingw*|cygwin*) exe=.exe ;;
esac
echo "Test artifacts: $work"
trap 'echo "Test artifacts: $work" >&2' EXIT

unset GGUF_CHECK GGUF_IGNORE_UNUSED SERVE TOK_ONLY
export COLI_CUDA=0 COLI_VULKAN=0 COLI_METAL=0

make -C "$c_dir" qwen36 "tests/test_kolibri1_kernels$exe"
"$c_dir/tests/test_kolibri1_kernels$exe"
python3 "$c_dir/tools/gguf_import.py" "$model" "$work/model" --mode link

echo "Checking GGUF metadata and tensor shapes..."
GGUF_CHECK=1 SNAP="$work/model" "$c_dir/qwen36$exe" 0 4 2>&1 | tee "$work/header.log"

printf '%s\n' 'Erkläre in einem kurzen Satz, was ein Kolibri ist.' > "$work/prompt.txt"
echo "Running a short CPU inference..."
SNAP="$work/model" N_NEW="${N_NEW:-16}" "$c_dir/qwen36$exe" 0 4 "$work/prompt.txt" \
    2>&1 | tee "$work/inference.log"

echo "Smoke test completed. Inspect the generated text and logs for errors."
