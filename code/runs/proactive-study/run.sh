#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/engram-repro/src:$PWD/runtime/fast-kernels" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export TMPDIR="$PWD/runtime/tmp" XDG_CACHE_HOME="$PWD/runtime/cache" TRITON_CACHE_DIR="$PWD/runtime/cache/triton" TOKENIZERS_PARALLELISM=false
exec runtime/venv/bin/python -u "runs/proactive-study/$1.py" "${@:2}"
