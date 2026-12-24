#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=runs/citation-study
if [[ "$1" == main ]]; then
    until [[ -s checkpoints/citation-study/finished.json ]]; do sleep 3; done
    bash "$p/run.sh" oracle
    until [[ -s "$p/selection.json" ]]; do sleep 3; done
    bash "$p/run.sh" solve trained rescue
else
    until [[ -s "$p/selection.json" ]]; do sleep 3; done
    bash "$p/run.sh" solve wider
fi

