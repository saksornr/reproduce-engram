#!/usr/bin/env bash
# Run after the original 4B parent, verifier, notes and passage index are available.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=runs/list-correction
export CUDA_VISIBLE_DEVICES="${LIST_POLICY_GPU:-0}"
for split in train dev test; do
    bash "$stage/run.sh" search initial "$split"
done
bash "$stage/run.sh" draft train dev test
bash "$stage/expand.sh"
if [[ ! -s "$stage/selection.json" ]]; then
    bash "$stage/run.sh" train
fi
for mode in draft frozen; do
    bash "$stage/run.sh" evaluate "$mode"
done
bash "$stage/run.sh" select_checkpoint
bash "$stage/run.sh" evaluate trained
if [[ ! -s "$stage/closed-book.jsonl" ]]; then
    bash "$stage/run.sh" closed_book
fi
CUDA_VISIBLE_DEVICES="${LIST_JUDGE_GPU:-$CUDA_VISIBLE_DEVICES}" bash "$stage/judge.sh"
bash "$stage/run.sh" report
