#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=runs/proactive-study
wait_file() {
    for ((i=0;i<720;i++)); do
        if [[ -s "$1" ]]; then return; fi
        sleep 5
    done
    return 1
}
case "$1" in
 prepare)
    wait_file "$p/notes.sqlite3"
    bash "$p/run.sh" prepare "$2" "${@:3}"
    ;;
 train)
    wait_file "$p/training.jsonl"
    bash "$p/run.sh" train
    ;;
 solve)
    mode=$2
    split=${3:-eval}
    packets=$p/packets/$split
    if [[ "$mode" == raw ]]; then packets=$packets-raw; fi
    if [[ "$split" == eval ]]; then last=$(head -80 engram-repro/splits/eval.txt | tail -1)
    else last=$(tail -1 "runs/grpo-study-med/$split.txt"); fi
    wait_file "$packets/$last.json"
    if [[ "$mode" == trained ]]; then wait_file checkpoints/proactive-study/final/adapter_model.safetensors; fi
    bash "$p/run.sh" solve "$mode" "$split"
    ;;
 judge)
    wait_file runs/proactive-trained/proactive-trained.eval.jsonl
    export CH_RUN_NAME=proactive-trained CH_JUDGE_PORT=18405 CH_JUDGE_RUNS='proactive-control:80 proactive-trained:80 proactive-raw:80'
    bash engram-repro/jobs/eval_grpo_study_high.sh judge
    ;;
esac
