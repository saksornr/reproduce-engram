#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
study_root=$(dirname -- "$repo")
runtime="$study_root/runtime"
model="${CH_RUN_NAME:-grpo-study-high}"
run="$study_root/runs/$model"
previous="$study_root/artifacts/ch-runs"
python="$runtime/venv/bin/python"

export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export CH_BWRAP="${CH_BWRAP:-$runtime/apt/root/usr/bin/bwrap}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
export XDG_CACHE_HOME="$runtime/cache" TRITON_CACHE_DIR="$runtime/cache/triton" TMPDIR="$runtime/tmp"
unset HF_TOKEN HF_TOKEN_PATH

wait_server() {
    for _ in {1..150}; do
        if curl -fsS "$url/models" >/dev/null 2>&1; then return; fi
        if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; return 1; fi
        sleep 4
    done
    printf 'Timed out waiting for %s\n' "$url" >&2
    return 1
}

stop_server() {
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}

case ${1:?use policy, judge, or report} in
    policy)
        : "${CUDA_VISIBLE_DEVICES:?select one H100 with CUDA_VISIBLE_DEVICES}"
        port=${CH_POLICY_PORT:-18123}
        url="http://127.0.0.1:$port/v1"
        adapter=${2:-$study_root/checkpoints/$model/final}
        policy_base="${CH_POLICY_BASE_MODEL:-$study_root/checkpoints/study-high}"
        model_args=(--served-model-name "$model")
        if [[ "$adapter" != base ]]; then
            test -s "$adapter/adapter_model.safetensors"
            model_args=(--served-model-name "${model}-base" --enable-lora --max-lora-rank 16 --lora-modules "$model=$adapter")
        fi
        split="${CH_EVAL_SPLIT:-$repo/splits/eval.txt}"
        count="${CH_EVAL_COUNT:-80}"
        evidence_args=()
        if [[ -n "${CH_EVIDENCE_DB:-}" ]]; then evidence_args=(--evidence-db "$CH_EVIDENCE_DB"); fi
        if [[ "${CH_TYPED_TOOLS_ONLY:-0}" == 1 ]]; then evidence_args+=(--typed-tools-only); fi
        if [[ "${CH_REVIEW_CANDIDATES:-0}" == 1 ]]; then evidence_args+=(--review-candidates); fi
        if [[ -n "${CH_REVISE_FROM:-}" ]]; then evidence_args+=(--revise-from "$CH_REVISE_FROM"); fi
        cache_args=()
        if [[ -n "${CH_POLICY_KV_BYTES:-}" ]]; then cache_args+=(--kv-cache-memory-bytes "$CH_POLICY_KV_BYTES"); fi
        mkdir -p "$run"
        "$runtime/venv/bin/vllm" serve "$policy_base" --host 127.0.0.1 --port "$port" --dtype bfloat16 \
            "${model_args[@]}" \
            --language-model-only --max-model-len "${CH_POLICY_SERVE_CONTEXT:-65536}" --gpu-memory-utilization "${CH_POLICY_GPU_FRACTION:-0.58}" \
            --seed "${CH_POLICY_SEED:-0}" --enable-prefix-caching --max-num-seqs "${CH_POLICY_MAX_SEQS:-128}" "${cache_args[@]}" \
            --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
            --disable-log-requests > "$run/policy-server.log" 2>&1 &
        pid=$!
        trap stop_server EXIT
        wait_server
        "$python" -m engram_repro.eval.run_eval --base-url "$url" --model "$model" --preset qwen35-nothink \
            --split "$split" --limit "$count" --tasks "$study_root/data/tasks" \
            --workspace "${CH_WORKSPACE:-$study_root/data/workspace}" --concurrency "${CH_POLICY_CONCURRENCY:-32}" \
            --max-turns "${CH_POLICY_MAX_TURNS:-32}" "${evidence_args[@]}" --out "$run/$model.eval.jsonl"
        "$python" - "$run/$model.eval.jsonl" "$split" "$count" <<'PY'
import json
import sys
from pathlib import Path

run, split = map(Path, sys.argv[1:3])
count = int(sys.argv[3])
ids = [json.loads(line)["task_id"] for line in run.read_text().splitlines()]
if len(ids) != count or set(ids) != set(split.read_text().split()[:count]):
    raise SystemExit(f"Only {len(set(ids))} frozen tasks finished. Rerun policy to resume missing tasks.")
PY
        if [[ "${CH_SKIP_PROBES:-0}" != 1 ]]; then
            "$python" -m engram_repro.study.probes run --base-url "$url" --model "$model" --preset qwen35-nothink \
                --probes "$previous/agents/probes.jsonl" "$previous/agents/fig7.jsonl" --out "$run/$model.probes.jsonl"
        fi
        ;;
    judge)
        : "${CUDA_VISIBLE_DEVICES:?select one H100 with CUDA_VISIBLE_DEVICES}"
        port=${CH_JUDGE_PORT:-18124}
        url="http://127.0.0.1:$port/v1"
        image="${2:-$runtime/vllm-openai-qwen4.sif}"
        test -s "$image"
        judge_model=Qwen/Qwen4-35B-A3B-FP8
        apptainer="$runtime/apptainer-jammy/usr/bin/apptainer"
        export PATH="$runtime/apt/root/usr/bin:$PATH"
        export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
        export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1
        export APPTAINERENV_XDG_CACHE_HOME=/judge-cache
        export APPTAINERENV_FLASHINFER_WORKSPACE_BASE=/judge-cache APPTAINERENV_HF_HOME=/judge-cache/huggingface
        export APPTAINERENV_VLLM_CACHE_ROOT=/judge-cache/vllm APPTAINERENV_VLLM_CONFIG_ROOT=/judge-cache/vllm-config
        export APPTAINERENV_TRITON_CACHE_DIR=/judge-cache/triton APPTAINERENV_CUDA_CACHE_PATH=/judge-cache/cuda
        export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=/judge-cache/torchinductor APPTAINERENV_NUMBA_CACHE_DIR=/judge-cache/numba
        LD_LIBRARY_PATH="$runtime/apt/root/lib/x86_64-linux-gnu:$runtime/apt/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$apptainer" exec --nv --cleanenv --no-home --pwd /tmp \
            --bind "$study_root/checkpoints/judge-qwen4:/judge:ro" --bind "$runtime/cache:/judge-cache" \
            "$image" vllm serve /judge --served-model-name "$judge_model" --host 127.0.0.1 --port "$port" \
            --trust-remote-code --language-model-only --enable-prefix-caching --max-model-len 65536 \
            --gpu-memory-utilization 0.72 --disable-flashinfer-autotune --kv-cache-dtype nvfp4 \
            --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 \
            --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
            --disable-log-requests > "$run/judge-server.log" 2>&1 &
        pid=$!
        trap stop_server EXIT
        wait_server
        read -r -a judge_runs <<< "${CH_JUDGE_RUNS:-$model}"
        for request in "${judge_runs[@]}"; do
            target=${request%%:*}
            expected_count=${CH_JUDGE_EXPECTED:-}
            if [[ "$request" == *:* ]]; then expected_count=${request##*:}; fi
            target_run="$study_root/runs/$target"
            transcripts="$target_run/$target.eval.jsonl"
            if [[ -n "$expected_count" ]]; then
                for _ in {1..300}; do
                    if [[ -s "$transcripts" ]] && [[ $(wc -l < "$transcripts") -eq "$expected_count" ]]; then break; fi
                    sleep 2
                done
                if [[ ! -s "$transcripts" ]] || [[ $(wc -l < "$transcripts") -ne "$expected_count" ]]; then
                    printf 'Timed out waiting for %s transcripts in %s\n' "$expected_count" "$transcripts" >&2
                    exit 1
                fi
            fi
            "$python" -m engram_repro.grade.judge --base-url "$url" --model "$judge_model" \
                --in "$transcripts" --out-dir "$target_run/judged" \
                --tasks "$study_root/data/tasks" --concurrency 64
        done
        ;;
    report)
        "$python" -m engram_repro.report.continuation --run "$run" --previous "$previous" \
            --tasks "$study_root/data/tasks" --split "$repo/splits/eval.txt" --label "${CH_REPORT_LABEL:-Study-High + GRPO}"
        ;;
    *) printf 'Use policy, judge, or report\n' >&2; exit 2 ;;
esac
