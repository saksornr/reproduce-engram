set -eu
cd "$(dirname "$0")/../.."
# Use the successor server so the original audit can finish independently.
until [[ -s runs/study-med-evidence/judge-server.log ]] && curl -fsS http://127.0.0.1:18344/v1/models >/dev/null 2>&1; do sleep 5; done
for m in study-med base-qwen35; do
 name="evidence-diagnostic-$m"
 until [[ -s "runs/$name/$name.eval.jsonl" ]]; do sleep 4; done
 bash runs/study-med-evidence/grade_runs.sh "$name"
done
python runs/study-med-evidence/analyze.py
