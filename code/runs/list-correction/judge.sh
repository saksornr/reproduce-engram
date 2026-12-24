#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=runs/list-correction
# The draft generator on this GPU exits after writing all 213 plans.
until [[ $(find "$p/draft" -name '*.json' | wc -l) -eq 213 ]];do sleep 4;done
sleep 12
export CH_RUN_NAME=list-correction CH_JUDGE_PORT=18422
bash engram-repro/jobs/serve_study_judge.sh &
server=$!
cleanup() { kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; }
trap cleanup EXIT
url=http://127.0.0.1:18422/v1
for ((i=0;i<200;i++));do
 if curl -fsS "$url/models" >/dev/null 2>&1;then break;fi
 kill -0 "$server" || exit 1
 sleep 4
done
export PYTHONPATH="$PWD/engram-repro/src"
for mode in draft frozen trained;do
 for split in fresh historical;do
  name=list-$mode-$split
  f="runs/$name/$name.eval.jsonl"
  until [[ -s "$f" ]];do sleep 4;done
  dst="runs/$name/judged/$name.eval.judged.jsonl"
  if [[ ! -s "$dst" || $(wc -l < "$dst") -ne $(wc -l < "$f") ]];then
   runtime/venv/bin/python -m engram_repro.grade.judge --base-url "$url" --in "$f" --out-dir "runs/$name/judged" --tasks data/tasks --concurrency 64
  fi
  bash "$p/run.sh" retry_grades "$dst" "$url"
 done
done
