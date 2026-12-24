set -eu
cd "$(dirname "$0")/../.."
jobs=runs/study-med-evidence
until [[ -s checkpoints/study-med-evidence/checkpoint-8/trainer_state.json && -s runs/study-med-teacher/judged/study-med-teacher.eval.judged.jsonl ]]; do sleep 8; done
sleep 15
export XDG_CACHE_HOME="$PWD/runtime/cache" PYTHONPATH="$PWD/engram-repro/src:$PWD/runtime/fast-kernels" TMPDIR="$PWD/runtime/tmp" HF_HUB_OFFLINE=1 CH_MATTER_NOTES="$PWD/$jobs/notes.sqlite3"
runtime/venv/bin/python "$jobs/train_reader.py" > "$jobs/reader-training.log" 2>&1
CH_POLICY_PORT=18346 bash "$jobs/policy.sh" study-notes-dev-reader study-med "$PWD/checkpoints/study-med-verified-reader/final" dev
bash "$jobs/grade_runs.sh" study-notes-dev-reader
