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

mkdir -p "$run"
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

wait "$pid"
