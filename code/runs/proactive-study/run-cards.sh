#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=runs/proactive-study
for ((i=0;i<900;i++));do
 if [[ -s "$p/cards-ready.json" ]];then break;fi
 sleep 4
done
bash "$p/run.sh" card_packets
bash "$p/run.sh" wide dev cards
