#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/engram-repro/src:$PWD/runtime/fast-kernels"
export CH_RUN_NAME=study-med-evidence
export CH_TRAIN_CONFIG="../runs/$CH_RUN_NAME/training-config.yaml"
run="$PWD/runs/$CH_RUN_NAME"
corpus=$(cat runtime/local-corpus.path)
export CH_WORKSPACE="$corpus/workspace" CH_EVIDENCE_DB="$corpus/evidence.sqlite3" CH_TYPED_TOOLS_ONLY=1
export CH_MATTER_NOTES="$run/notes.sqlite3"
export CH_CRITERION_JUDGE_URL=http://127.0.0.1:18344/v1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
while [[ ! -s "$run/notes.sqlite3" ]]; do
    if [[ $(wc -l < "$run/notes.jsonl") -eq 266 ]]; then
        runtime/venv/bin/python -m engram_repro.env.notes "$run/notes.jsonl" "$run/notes.sqlite3"
    else sleep 10; fi
done
until curl -fsS "$CH_CRITERION_JUDGE_URL/models" >/dev/null 2>&1; do sleep 4; done
exec bash engram-repro/jobs/grpo_study_high.sh --force-final --local-only "$@" > "$run/training.log" 2>&1
