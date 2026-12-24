#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/engram-repro/src:$PWD/runs/list-correction:$PWD/runtime/fast-kernels"
export XDG_CACHE_HOME="$PWD/runtime/cache" TMPDIR="$PWD/runtime/tmp" TRITON_CACHE_DIR="$PWD/runtime/cache/triton"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
exec runtime/venv/bin/python -u "runs/citation-study/$1.py" "${@:2}"

