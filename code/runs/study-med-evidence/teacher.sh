set -eu
cd "$(dirname "$0")/../.."
until [[ -s runs/study-med-evidence/judge-server.log ]] && curl -fsS http://127.0.0.1:18344/v1/models >/dev/null 2>&1; do sleep 5; done
export PYTHONPATH="$PWD/engram-repro/src"
runtime/venv/bin/python runs/study-med-evidence/demonstrations.py
bash runs/study-med-evidence/grade_runs.sh study-med-teacher
