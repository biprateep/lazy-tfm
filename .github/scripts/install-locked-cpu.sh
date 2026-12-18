#!/usr/bin/env bash
# Installs the locked environment on Linux with CPU-only PyTorch, dropping the
# CUDA wheels that uv.lock pins for Linux. Additional flags (such as --group
# dev or --group docs) are forwarded to `uv export`.
set -euo pipefail

python_version=3.12
export_args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --python)
      python_version=${2:?missing value for --python}
      shift 2
      ;;
    *)
      export_args+=("$1")
      shift
      ;;
  esac
done

tmp_dir=$(mktemp -d)
cleanup() {
  rm -f "$tmp_dir/requirements.txt" "$tmp_dir/requirements-cpu.txt"
  rmdir "$tmp_dir" 2>/dev/null || true
}
trap cleanup EXIT

uv export --locked --no-hashes --no-emit-project "${export_args[@]}" \
  > "$tmp_dir/requirements.txt"
grep -vE '^(nvidia-|triton)' "$tmp_dir/requirements.txt" \
  > "$tmp_dir/requirements-cpu.txt"
uv venv --python "$python_version"
uv pip install --python .venv/bin/python --torch-backend cpu -r "$tmp_dir/requirements-cpu.txt" -e .
