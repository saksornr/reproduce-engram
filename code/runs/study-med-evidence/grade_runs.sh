set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/engram-repro/src"
for run in "$@"; do
 runtime/venv/bin/python -m engram_repro.grade.judge --base-url http://127.0.0.1:18344/v1 --in "runs/$run/$run.eval.jsonl" --out-dir "runs/$run/judged" --tasks data/tasks
done
