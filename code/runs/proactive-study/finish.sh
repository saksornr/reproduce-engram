#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=runs/proactive-study
until [[ -s "$p/verification-gate.json" && -s "$p/closed-book.jsonl" ]];do sleep 5;done
names=(raw control trained wide cards)
if python -c "import json,sys;sys.exit(0 if json.load(open('runs/proactive-study/verification-gate.json'))['pass_gate'] else 1)";then names+=(verified);fi
for n in "${names[@]}";do
 f="runs/proactive-$n/judged/proactive-$n.eval.judged.jsonl"
 until [[ -s "$f" && $(wc -l < "$f") -eq 80 ]];do sleep 5;done
done
bash "$p/run.sh" analysis
