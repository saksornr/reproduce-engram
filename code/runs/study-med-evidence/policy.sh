#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
name=$1
policy=$2
adapter=$3
setname=$4
export PYTHONPATH="$PWD/runtime/fast-kernels"
corpus=$(cat runtime/local-corpus.path)
export CH_WORKSPACE="$corpus/workspace" CH_EVIDENCE_DB="$corpus/evidence.sqlite3"
export CH_MATTER_NOTES="$PWD/runs/study-med-evidence/notes.sqlite3" CH_TYPED_TOOLS_ONLY=1
export CH_POLICY_BASE_MODEL="$PWD/checkpoints/$policy" CH_RUN_NAME="$name"
export CH_POLICY_PORT="${CH_POLICY_PORT:-18345}" CH_POLICY_GPU_FRACTION="${CH_POLICY_GPU_FRACTION:-0.46}" CH_POLICY_CONCURRENCY="${CH_POLICY_CONCURRENCY:-12}" CH_POLICY_MAX_TURNS=6
export CH_POLICY_SERVE_CONTEXT="${CH_POLICY_SERVE_CONTEXT:-131072}" CH_POLICY_MAX_SEQS="${CH_POLICY_MAX_SEQS:-16}" CH_POLICY_KV_BYTES="${CH_POLICY_KV_BYTES:-6442450944}"
if [[ "$setname" == dev ]]; then
 export CH_EVAL_SPLIT="$PWD/runs/grpo-study-med/dev.txt" CH_EVAL_COUNT=19 CH_SKIP_PROBES=1
else export CH_EVAL_COUNT=80 CH_SKIP_PROBES="${CH_SKIP_PROBES:-1}"; fi
mkdir -p "runs/$name"
exec bash engram-repro/jobs/eval_grpo_study_high.sh policy "$adapter" > "runs/$name/policy.log" 2>&1
