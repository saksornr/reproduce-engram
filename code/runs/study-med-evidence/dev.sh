#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
jobs=runs/study-med-evidence
while [[ ! -s "$jobs/notes.sqlite3" ]]; do sleep 8; done
for variant in study-med base-qwen35 step-4 step-8; do
 name="study-notes-dev-$variant"
 model=study-med
 adapter=base
 if [[ "$variant" == step-* ]]; then
    step=${variant#step-}
    adapter="$PWD/checkpoints/study-med-evidence/checkpoint-$step"
    until [[ -s "$adapter/trainer_state.json" ]]; do sleep 8; done
 elif [[ "$variant" == base-qwen35 ]]; then model=base-qwen35; fi
 if [[ ! -s "runs/$name/judged/$name.eval.judged.jsonl" ]]; then
    bash "$jobs/policy.sh" "$name" "$model" "$adapter" dev
    bash "$jobs/grade_runs.sh" "$name"
 fi
done
