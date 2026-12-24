#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=runs/citation-study
student_gpu="${CITATION_STUDENT_GPU:-0}"
judge_gpu="${CITATION_JUDGE_GPU:-2}"

stage_run() {
    CUDA_VISIBLE_DEVICES="$student_gpu" bash "$stage/run.sh" "$@"
}

stage_run sources
stage_run evidence
stage_run budget
stage_run test_citations
[[ -s "$stage/study-cost.json" ]] || stage_run study
[[ -s "$stage/extra-study-cost.json" ]] || stage_run augment
[[ -s "$stage/practice.json" ]] || stage_run practice
for fold in -1 0 1 2; do
    stage_run train "$fold"
done
stage_run choose_checkpoint
stage_run oracle
stage_run oracle quoted

CH_RUN_NAME=citation-study CH_JUDGE_PORT=18432 CUDA_VISIBLE_DEVICES="$judge_gpu" \
    bash engram-repro/jobs/serve_study_judge.sh &
judge_pid=$!
trap 'kill "$judge_pid" 2>/dev/null || true; wait "$judge_pid" 2>/dev/null || true' EXIT
stage_run grade citation-dev-natural citation-dev-oracle citation-dev-quoted-natural citation-dev-quoted-oracle
stage_run solve writer frozen trained rescue wider
stage_run protected_eval
stage_run followup
stage_run grade
stage_run audit
stage_run grade citation-protected-historical citation-protected-fresh
stage_run audit protected
if [[ -s runs/citation-quoted-historical/citation-quoted-historical.eval.jsonl ]]; then
    stage_run grade citation-quoted-historical citation-quoted-fresh
    stage_run audit quoted
fi
stage_run report
