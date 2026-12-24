set -eu
cd "$(dirname "$0")/../.."
while [[ ! -s runs/study-med-ranking-audit/judged/study-med-ranking-audit.eval.judged.jsonl ]]; do sleep 5; done
while curl -fsS http://127.0.0.1:18344/v1/models >/dev/null 2>&1; do sleep 3; done
sleep 10
export CH_RUN_NAME=study-med-evidence CH_JUDGE_PORT=18344
exec timeout 3h bash engram-repro/jobs/serve_study_judge.sh
