set -eu
cd "$(dirname "$0")/../.."
jobs=runs/study-med-evidence
run=study-notes-grpo-step-8
bash "$jobs/policy.sh" "$run" study-med "$PWD/checkpoints/study-med-evidence/checkpoint-8" test
bash "$jobs/grade_runs.sh" "$run"
