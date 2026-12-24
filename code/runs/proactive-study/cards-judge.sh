#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
run=proactive-cards
until [[ -s runs/$run/$run.eval.jsonl && $(wc -l < runs/$run/$run.eval.jsonl) -eq 80 ]];do sleep 8;done
export PYTHONPATH="$PWD/engram-repro/src"
for port in 18406 18405;do
 if curl -fsS "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1;then
  if runtime/venv/bin/python -m engram_repro.grade.judge --base-url "http://127.0.0.1:$port/v1" --in "runs/$run/$run.eval.jsonl" --out-dir "runs/$run/judged" --tasks data/tasks;then exit 0;fi
 fi
done
export CH_RUN_NAME=$run CH_JUDGE_PORT=18407 CH_JUDGE_RUNS="$run:80"
bash engram-repro/jobs/eval_grpo_study_high.sh judge
