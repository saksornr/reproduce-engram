set -eu
cd "$(dirname "$0")/../.."
jobs=runs/study-med-evidence
CH_POLICY_SEED=37 bash "$jobs/policy.sh" study-notes-repeat-parent study-med base dev
bash "$jobs/grade_runs.sh" study-notes-repeat-parent
