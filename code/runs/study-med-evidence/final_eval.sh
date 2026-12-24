set -eu
cd "$(dirname "$0")/../.."
jobs=runs/study-med-evidence
for m in study-med base-qwen35 step-4 step-8 reader midpoint; do
 until [[ -s "runs/study-notes-dev-$m/judged/study-notes-dev-$m.eval.judged.jsonl" ]]; do sleep 8; done
done
adapter=$(python "$jobs/choose.py")
for kind in parent candidate; do
 run="study-notes-repeat-$kind"
 if [[ -s "runs/$run/judged/$run.eval.judged.jsonl" ]]; then continue; fi
 model=study-med
 a=base
 if [[ "$kind" == candidate ]]; then a="$adapter"; if [[ "$a" == base ]]; then model=study-med-midpoint-reader; fi; fi
 CH_POLICY_SEED=37 bash "$jobs/policy.sh" "$run" "$model" "$a" dev
 bash "$jobs/grade_runs.sh" "$run"
done
python "$jobs/choose.py" lock
model=study-med
if [[ "$adapter" == base ]]; then model=study-med-midpoint-reader; fi
CH_SKIP_PROBES=0 bash "$jobs/policy.sh" study-notes-selected "$model" "$adapter" test
bash "$jobs/grade_runs.sh" study-notes-selected
