#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=runs/proactive-study
for ((i=0;i<720;i++));do
 if [[ -s checkpoints/proactive-study/final/adapter_model.safetensors ]];then break;fi
 sleep 5
done
if [[ ! -s checkpoints/proactive-study-midpoint/model.safetensors.index.json ]];then bash "$p/run.sh" blend;fi
bash "$p/run.sh" wide dev
bash "$p/run.sh" wide eval
