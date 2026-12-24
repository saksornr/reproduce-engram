"""Post 1 Fig 4 behaviour metrics from agent transcripts.

  first_call_targeted_search : first tool call is rg/grep/find with a search term absent from the prompt
  first_msg_mentions_gold    : the first assistant message (content + reasoning) names a gold matter id
  new_filter_terms           : search terms per rollout absent from the prompt and all earlier tool output
  matters_per_search         : unique matter ids returned per search command (searches returning >=1)
  turns_to_first_gold        : assistant turns until a tool result first contains a gold matter id

    python -m engram_repro.eval.behavior runs/j2/*.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
from statistics import mean

from engram_repro.grade.rules import MATTER_RE, classify, load_tasks

SEARCH_RE = re.compile(r"\b(rg|grep|find|ag)\b")
STOP = {"workspace", "matters", "head", "sort", "uniq", "true", "false", "null"}


def gold_matters(task: dict) -> set[str]:
    return {r.matter for r in map(classify, task["criteria"]) if r is not None and r.kind == "matter"}


def search_terms(cmd: str) -> list[str]:
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = cmd.split()
    terms = []
    for t in toks:
        if t.startswith("-") or "/" in t or t in ("|", "&&", ";"):
            continue
        for w in re.findall(r"[A-Za-z][A-Za-z0-9&'-]{3,}", t):
            if w.lower() not in STOP and not SEARCH_RE.fullmatch(w):
                terms.append(w.lower())
    return terms


def tool_calls(t: dict):
    """Yield (assistant_turn_index, tool_name, command, tool_output) in order.

    Tool results follow their assistant message in call order, so pair them positionally
    (robust to duplicate tool_call ids)."""
    turn = 0
    pending: list = []
    for m in t["messages"]:
        role = m.get("role")
        if role == "assistant":
            turn += 1
            pending = []
            for tc in m.get("tool_calls") or []:
                args = tc["function"]["arguments"]
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except json.JSONDecodeError:
                    args = {}
                name = tc["function"]["name"]
                if name == "search":
                    cmd = args.get("query", "")
                else:
                    cmd = args.get("command") or f"read {args.get('path', '')}"
                pending.append((turn, name, cmd))
        elif role == "tool" and pending:
            tn, name, cmd = pending.pop(0)
            yield tn, name, cmd, m.get("content", "")


def behaviour(t: dict, task: dict) -> dict:
    gold = gold_matters(task)
    prompt = " ".join(m.get("content", "") for m in t["messages"][:2]).lower()
    first_asst = next((m for m in t["messages"] if m.get("role") == "assistant"), {})
    first_text = (first_asst.get("content") or "") + " " + (first_asst.get("reasoning_content") or "")
    calls = list(tool_calls(t))
    seen = prompt
    new_terms, per_search, first_gold = 0, [], None
    first_targeted = False
    for i, (turn, name, cmd, out) in enumerate(calls):
        if name == "search" or (name == "bash" and SEARCH_RE.search(cmd)):
            terms = search_terms(cmd)
            novel = [w for w in terms if w not in seen]
            new_terms += len(novel)
            if i == 0:
                first_targeted = any(w not in prompt for w in terms)
            ms = set(MATTER_RE.findall(out))
            if ms:
                per_search.append(len(ms))
        if first_gold is None and gold & set(MATTER_RE.findall(out)):
            first_gold = turn
        seen += " " + out.lower()
    return {
        "first_call_targeted_search": first_targeted,
        "first_msg_mentions_gold": bool(gold & set(MATTER_RE.findall(first_text))),
        "new_filter_terms": new_terms,
        "matters_per_search": mean(per_search) if per_search else None,
        "turns_to_first_gold": first_gold,
    }


def summarize(transcripts: list[dict], tasks: dict) -> dict:
    rows = [behaviour(t, tasks[t["task_id"]]) for t in transcripts]
    mps = [r["matters_per_search"] for r in rows if r["matters_per_search"] is not None]
    ttg = [r["turns_to_first_gold"] for r in rows if r["turns_to_first_gold"] is not None]
    return {
        "n": len(rows),
        "first_call_targeted_search": round(mean(r["first_call_targeted_search"] for r in rows), 3),
        "first_msg_mentions_gold": round(mean(r["first_msg_mentions_gold"] for r in rows), 3),
        "new_filter_terms_per_rollout": round(mean(r["new_filter_terms"] for r in rows), 2),
        "unique_matters_per_search": round(mean(mps), 2) if mps else None,
        "turns_to_first_gold": round(mean(ttg), 2) if ttg else None,
        "reached_gold_share": round(len(ttg) / len(rows), 3),
    }


def main(argv: list[str] | None = None) -> int:
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks.expanduser())
    by_model: dict[str, list] = {}
    for p in a.runs:
        for line in open(p):
            if line.strip():
                t = json.loads(line)
                by_model.setdefault(t["model"], []).append(t)
    for m, ts in sorted(by_model.items()):
        print(json.dumps({"model": m, **summarize(ts, tasks)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
