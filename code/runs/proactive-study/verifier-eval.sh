#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=runs/proactive-study
for ((i=0;i<900;i++));do
 if [[ -s "$p/verifier-training.json" && -s runs/proactive-cards-dev/proactive-cards-dev.eval.jsonl && $(wc -l < runs/proactive-cards-dev/proactive-cards-dev.eval.jsonl) -eq 19 ]];then break;fi
 sleep 5
done
bash "$p/run.sh" verify_solve
