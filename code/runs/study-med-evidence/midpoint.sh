set -eu
cd "$(dirname "$0")/../.."
jobs=runs/study-med-evidence
runtime/venv/bin/python "$jobs/interpolate.py" > "$jobs/midpoint-build.log" 2>&1
CH_POLICY_PORT=18349 bash "$jobs/policy.sh" study-notes-dev-midpoint study-med-midpoint-reader base dev
bash "$jobs/grade_runs.sh" study-notes-dev-midpoint
