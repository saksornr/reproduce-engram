#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=runs/citation-study
until [[ -s runs/citation-frozen-fresh/citation-frozen-fresh.eval.jsonl ]]; do sleep 4; done
bash "$p/run.sh" followup
if [[ -s runs/citation-quoted-historical/citation-quoted-historical.eval.jsonl ]]; then
    bash "$p/run.sh" grade citation-quoted-historical citation-quoted-fresh
    bash "$p/run.sh" audit quoted
fi

