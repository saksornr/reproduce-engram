#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/engram-repro/src:$PWD/runtime/fast-kernels"
export TMPDIR="$PWD/runtime/tmp" XDG_CACHE_HOME="$PWD/runtime/cache" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
for model in study-med base-qwen35; do
 runtime/venv/bin/python runs/study-med-evidence/diagnose.py "$model" > "runs/study-med-evidence/$model.log" 2>&1
done
