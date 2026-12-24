"""Run the agent on a task split against one or more OpenAI-compatible vLLM endpoints.

Appends one transcript per line to --out (resumable: finished task ids are skipped).

    python -m engram_repro.eval.run_eval --base-url http://localhost:8000/v1 --model Qwen/Qwen3.5-4B \
        --split splits/eval.txt --out runs/j2/qwen3.5-4b.eval.jsonl --workspace /workspace --concurrency 64
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from engram_repro.env.agent import revise_answer, run_episode
from engram_repro.env.evidence import EvidenceIndex
from engram_repro.env.tools import Workspace
from engram_repro.eval.evidence_review import review_episode
from engram_repro.grade.rules import grade, load_tasks

# Per-model sampling (vLLM recipes / model cards). reasoning_effort only applies to Qwen4.
PRESETS = {
    "qwen4-think": dict(temperature=1.0, top_p=0.95, extra_body={"top_k": 20, "reasoning_effort": "high"}),
    "qwen4-nothink": dict(temperature=0.7, top_p=0.8,
                          extra_body={"top_k": 20, "presence_penalty": 1.5, "reasoning_effort": "none"}),
    "qwen35-nothink": dict(temperature=0.7, top_p=0.8,
                           extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}),
}


def main(argv: list[str] | None = None) -> int:
    from openai import OpenAI

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", nargs="+", required=True)
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--label", default=None, help="model label stored in transcripts (default: --model)")
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workspace", default="/workspace")
    ap.add_argument("--evidence-db", type=Path)
    ap.add_argument("--typed-tools-only", action="store_true", help="Use the evidence index and file reader.")
    ap.add_argument("--first-search", action="store_true", default=os.environ.get("CH_FIRST_SEARCH") == "1",
                    help="Require one indexed lookup before the policy can answer.")
    ap.add_argument("--review-candidates", action="store_true", help="Verify indexed leads before synthesizing the answer.")
    ap.add_argument("--revise-from", type=Path, help="Revisit the evidence in these already generated transcripts.")
    ap.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-turns", type=int, default=32)
    ap.add_argument("--max-context", type=int, default=48_000)
    ap.add_argument("--max-tokens-per-turn", type=int, default=4096)
    ap.add_argument("--time-limit-s", type=float, default=1200)
    a = ap.parse_args(argv)
    if (a.typed_tools_only or a.first_search or a.review_candidates) and not a.evidence_db:
        ap.error("Indexed search modes require --evidence-db")

    tasks = load_tasks(a.tasks.expanduser())
    ids = a.split.read_text().split()[: a.limit]
    existing = {}
    if a.revise_from:
        with a.revise_from.open() as fp:
            existing = {row["task_id"]: row for line in fp if line.strip() for row in [json.loads(line)]}
        if set(ids) - existing.keys():
            ap.error("--revise-from must contain transcripts for every evaluated task")
    done = set()
    if a.out.exists():
        done = {json.loads(line)["task_id"] for line in open(a.out) if line.strip()}
    todo = [i for i in ids if i not in done]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    clients = [OpenAI(base_url=u, api_key="EMPTY", timeout=900) for u in a.base_url]
    ws = Workspace(a.workspace)
    index = EvidenceIndex(a.evidence_db) if a.evidence_db else None
    lock = threading.Lock()
    label = a.label or a.model
    p = PRESETS[a.preset]
    t0 = time.time()

    def one(k_tid):
        k, tid = k_tid
        client, task = clients[k % len(clients)], tasks[tid]
        if existing:
            d = revise_answer(client, a.model, existing[tid], p["extra_body"])
        elif a.review_candidates:
            tr = review_episode(client, a.model, task, index, reviewers, p["extra_body"])
            d = tr.to_json()
        else:
            tr = run_episode(client, a.model, task, ws, max_turns=a.max_turns,
                             max_context=a.max_context, max_tokens_per_turn=a.max_tokens_per_turn,
                             temperature=p["temperature"], top_p=p["top_p"], extra_body=p["extra_body"],
                             time_limit_s=a.time_limit_s, index=index, typed_tools_only=a.typed_tools_only,
                             first_search=a.first_search)
            d = tr.to_json()
        d["model"] = label
        g = grade(task, d["answer"])
        d["rules"] = {k2: v for k2, v in g["verdicts"].items()}
        with lock, open(a.out, "a") as f:
            f.write(json.dumps(d) + "\n")
        return d

    n = 0
    with ThreadPoolExecutor(96) as reviewers, ThreadPoolExecutor(a.concurrency) as ex:
        futs = [ex.submit(one, x) for x in enumerate(todo)]
        for fu in as_completed(futs):
            try:
                d = fu.result()
            except Exception as e:  # noqa: BLE001 - keep the batch going; the task is retried on resume
                print(f"episode failed: {type(e).__name__}: {e}", flush=True)
                continue
            n += 1
            if n % 10 == 0 or n == len(todo):
                print(f"[{label}] {n}/{len(todo)} done, {time.time() - t0:.0f}s, last {d['task_id']} "
                      f"{d['finish_reason']} {d['trajectory_tokens']} tok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
