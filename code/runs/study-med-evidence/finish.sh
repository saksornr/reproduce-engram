set -eu
cd "$(dirname "$0")/../.."
jobs=runs/study-med-evidence
until [[ -s runs/study-midpoint-original-index/judged/study-midpoint-original-index.eval.judged.jsonl ]]; do sleep 5; done
export PYTHONPATH="$PWD/engram-repro/src"
runtime/venv/bin/python "$jobs/results.py"
runtime/venv/bin/python "$jobs/report.py"
runtime/venv/bin/python "$jobs/publish_results.py" report
