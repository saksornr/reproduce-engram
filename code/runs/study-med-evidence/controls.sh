set -eu
cd "$(dirname "$0")/../.."
jobs=runs/study-med-evidence
until [[ -s "$jobs/notes.sqlite3" ]]; do sleep 6; done
for model in base-qwen35 study-med; do
 run="study-notes-control-$model"
 bash "$jobs/policy.sh" "$run" "$model" base test
 bash "$jobs/grade_runs.sh" "$run"
done
