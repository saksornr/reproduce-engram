#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
study_root=$(dirname -- "$repo")
study_runtime="$study_root/runtime"
study_run="$study_root/runs/${CH_RUN_NAME:-grpo-study-high}"
study_python="$study_runtime/venv/bin/python"
study_config="${CH_TRAIN_CONFIG:-configs/grpo_study_high.yaml}"

: "${CUDA_VISIBLE_DEVICES:?select one H100 with CUDA_VISIBLE_DEVICES}"
export CH_WORKSPACE="${CH_WORKSPACE:-$study_root/data/workspace}"
export CH_TASKS="$study_root/data/tasks"
export CH_BWRAP="${CH_BWRAP:-$study_runtime/apt/root/usr/bin/bwrap}"
export CH_FORMAT_BONUS=0.03 CH_TRAIN_TOOL_CHARS=2400 CH_TRAIN_TOOL_TIMEOUT=4 CH_LAMBDA=0.1
export CH_TRAIN_ROLLOUT_LOG="$study_run/rollouts.jsonl"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
export XDG_CACHE_HOME="$study_runtime/cache" TRITON_CACHE_DIR="$study_runtime/cache/triton"
export TMPDIR="$study_runtime/tmp"

mkdir -p "$study_run"
cd "$repo"
"$study_python" - <<'PY'
import os
from engram_repro.env.tools import Workspace

workspace = Workspace(os.environ["CH_WORKSPACE"])
probe = workspace.bash("test ! -e /proc/self && rg --version | head -1")
if not probe.startswith("ripgrep "):
    raise SystemExit(f"isolated benchmark shell failed: {probe}")
PY
exec "$study_python" -u -m engram_repro.rl.train_grpo --config "$study_config" "$@"
