"""Metrics over agent transcripts (plan §4 Metrics).

Transcript file format: JSONL, one Transcript.to_json() per line, optionally with
"judge": {criterion_id: true/false} added by grade/judge.py.

Usage:
    python -m engram_repro.eval.metrics --runs runs/j2/*.jsonl [--download ch-runs/j2]
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from statistics import mean

from engram_repro.grade.rules import grade, load_tasks

# OpenRouter list prices, USD per token (fetched 2026-12-04). 4B: Qwen3.5-9B price as an upper bound.
PRICES = {
    "27b": {"in": 0.06e-6, "cache": 0.059e-6, "out": 1.96e-6},
    "4b": {"in": 0.085e-6, "cache": 0.085e-6, "out": 0.125e-6},
}


def price_key(model: str) -> str:
    return "27b" if "27b" in model.lower() else "4b"


def cost_perfect_cache(usage: list[dict], prices: dict) -> float:
    """Each turn re-sends the previous context: bill that prefix at the cache-read price (Post 1)."""
    cost, prev_ctx = 0.0, 0
    for u in usage:
        cached = min(prev_ctx, u["prompt_tokens"])
        new = u["prompt_tokens"] - cached
        cost += new * prices["in"] + cached * prices["cache"] + u["completion_tokens"] * prices["out"]
        prev_ctx = u["prompt_tokens"] + u["completion_tokens"]
    return cost


def verdicts_for(t: dict, task: dict, source: str) -> list[bool]:
    if source == "judge":
        j = t.get("judge") or {}
        return [bool(j.get(c["id"], False)) for c in task["criteria"]]
    g = grade(task, t.get("answer", ""))
    return [v for v in g["verdicts"].values() if v is not None]


def summarize(transcripts: list[dict], tasks: dict[str, dict], source: str = "rules") -> dict:
    rows = []
    for t in transcripts:
        task = tasks[t["task_id"]]
        v = verdicts_for(t, task, source)
        if not v:
            continue
        rate = sum(v) / len(v)
        toks = t.get("trajectory_tokens") or 0
        rows.append({
            "rate": rate,
            "all_pass": all(v),
            "tokens": toks,
            "pts_per_100k": rate / toks * 100_000 if toks else 0.0,
            "cost": cost_perfect_cache(t.get("usage", []), PRICES[price_key(t.get("model", ""))]) + sum(
                cost_perfect_cache([r["usage"]], PRICES[price_key(t.get("model", ""))]) for r in t.get("review", [])),
            "tool_calls": t.get("n_tool_calls", 0),
            "parse_fail": t.get("n_parse_failures", 0),
            "finish": t.get("finish_reason", ""),
        })
    if not rows:
        return {"n": 0}
    finish: dict[str, int] = {}
    for r in rows:
        finish[r["finish"]] = finish.get(r["finish"], 0) + 1
    calls = sum(r["tool_calls"] for r in rows)
    return {
        "n": len(rows),
        "grader": source,
        "mean_criteria_pass": round(mean(r["rate"] for r in rows), 4),
        "all_pass": round(mean(r["all_pass"] for r in rows), 4),
        "tokens_per_query": round(mean(r["tokens"] for r in rows)),
        "pts_per_100k": round(100 * mean(r["pts_per_100k"] for r in rows), 2),  # criteria points (%) per 100k tokens
        "usd_per_query": round(mean(r["cost"] for r in rows), 4),
        "parse_failure_rate": round(sum(r["parse_fail"] for r in rows) / max(calls + len(rows), 1), 4),
        "finish_reasons": finish,
    }


def load_jsonl(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        with open(p) as f:
            out.extend(json.loads(line) for line in f if line.strip())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--download", default=None, help="HF dataset path <owner>/<repo>/<subdir> to fetch first")
    ap.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    ap.add_argument("--grader", choices=["rules", "judge"], default="rules")
    a = ap.parse_args(argv)
    paths = list(a.runs)
    if a.download:
        from huggingface_hub import snapshot_download

        parts = a.download.split("/")  # <owner>/<repo>/<subdir...>
        repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
        local = snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=[f"{sub}/**"])
        paths += glob.glob(f"{local}/{sub}/**/*.jsonl", recursive=True)
    tasks = load_tasks(a.tasks.expanduser())
    by_model: dict[str, list[dict]] = {}
    for t in load_jsonl(paths):
        by_model.setdefault(t.get("model", "?"), []).append(t)
    for model, ts in sorted(by_model.items()):
        print(json.dumps({"model": model, **summarize(ts, tasks, a.grader)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
