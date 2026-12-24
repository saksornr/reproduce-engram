#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/engram-repro/src:$PWD/runtime/fast-kernels" XDG_CACHE_HOME="$PWD/runtime/cache" TMPDIR="$PWD/runtime/tmp" TRITON_CACHE_DIR="$PWD/runtime/cache/triton" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
exec runtime/venv/bin/python -u "runs/list-correction/$1.py" "${@:2}"
