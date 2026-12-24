set -eu
cd "$(dirname "$0")/../.."
run=study-midpoint-original-index
corpus=$(cat runtime/local-corpus.path)
export CH_POLICY_PORT=18350 CH_POLICY_MAX_SEQS=16 CH_POLICY_KV_BYTES=6442450944 CH_POLICY_GPU_FRACTION=0.25
export CH_POLICY_SERVE_CONTEXT=131072 CH_POLICY_CONCURRENCY=16 CH_POLICY_MAX_TURNS=6 CH_EVAL_COUNT=80 CH_SKIP_PROBES=1
export CH_WORKSPACE="$corpus/workspace" CH_EVIDENCE_DB="$corpus/evidence.sqlite3" CH_TYPED_TOOLS_ONLY=1
export CH_RUN_NAME="$run" CH_POLICY_BASE_MODEL="$PWD/checkpoints/study-med-midpoint-reader" PYTHONPATH="$PWD/runtime/fast-kernels"
unset CH_MATTER_NOTES
mkdir -p "runs/$run"
bash engram-repro/jobs/eval_grpo_study_high.sh policy base > "runs/$run/policy.log" 2>&1
bash runs/study-med-evidence/grade_runs.sh "$run"
