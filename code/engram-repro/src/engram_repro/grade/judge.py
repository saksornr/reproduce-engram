"""LLM rubric judge: Harvey LAB's rubric_criterion prompt sent to a local vLLM server
(Qwen/Qwen4-35B-A3B-FP8, reasoning_effort=none, temperature 0). One call per criterion.

Batch mode reads transcript JSONL files and writes them back with "judge": {crit_id: bool} and
"judge_reasoning": {crit_id: str}:

    python -m engram_repro.grade.judge --base-url http://localhost:8000/v1 --in runs/x.jsonl --out runs/x.judged.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Verbatim from harvey-labs lab_core/evaluation/prompts/rubric_criterion.txt (v1.4.0).
RUBRIC_PROMPT = """You are evaluating a legal AI agent's work product against a specific quality criterion.

## Task
{task_description}

## Agent's Output
{agent_output}

## Criterion
**{criterion_title}**

{match_criteria}

## Instructions
Evaluate the agent's output against the criterion above.
- **PASS**: The agent's output satisfies the criterion as described
- **FAIL**: The agent's output does not satisfy the criterion as described

Respond with JSON only:

```json
{{
  "reasoning": "Brief explanation",
  "verdict": "pass" | "fail"
}}
```"""

JUDGE_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
MAX_ANSWER_CHARS = 60_000


def parse_verdict(text: str) -> tuple[bool | None, str]:
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            v = str(d.get("verdict", "")).strip().lower()
            if v in ("pass", "fail"):
                return v == "pass", str(d.get("reasoning", ""))
        except json.JSONDecodeError:
            pass
    m = re.search(r'"?verdict"?\s*[:=]\s*"?(pass|fail)', t, re.I)
    if m:
        return m.group(1).lower() == "pass", t[:500]
    return None, t[:500]


def judge_criterion(client, task: dict, criterion: dict, answer: str, model: str = JUDGE_MODEL,
                    retries: int = 2) -> tuple[bool, str]:
    prompt = RUBRIC_PROMPT.format(task_description=task["title"], agent_output=answer[:MAX_ANSWER_CHARS] or "(empty)",
                                  criterion_title=criterion["title"], match_criteria=criterion["match_criteria"])
    last = ""
    for _ in range(retries + 1):
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                           temperature=0.0, max_tokens=600,
                                           extra_body={"reasoning_effort": "none"})
        v, why = parse_verdict(r.choices[0].message.content or "")
        if v is not None:
            return v, why
        last = why
    return False, f"unparseable judge output: {last}"


def judge_transcript(client, task: dict, t: dict, model: str = JUDGE_MODEL) -> dict:
    out, why = {}, {}
    for c in task["criteria"]:
        out[c["id"]], why[c["id"]] = judge_criterion(client, task, c, t.get("answer", ""), model)
    t = dict(t)
    t["judge"], t["judge_reasoning"], t["judge_model"] = out, why, model
    return t


def main(argv: list[str] | None = None) -> int:
    from openai import OpenAI

    from engram_repro.grade.rules import load_tasks

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", nargs="+", default=["http://localhost:8000/v1"],
                    help="one or more vLLM endpoints (round-robin)")
    ap.add_argument("--in", dest="inp", nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks.expanduser())
    clients = [OpenAI(base_url=u, api_key="EMPTY", timeout=600) for u in a.base_url]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for path in a.inp:
        ts = [json.loads(line) for line in open(path) if line.strip()]
        with ThreadPoolExecutor(a.concurrency) as ex:
            judged = list(ex.map(lambda it: judge_transcript(clients[it[0] % len(clients)], tasks[it[1]["task_id"]],
                                                             it[1], a.model), enumerate(ts)))
        dst = a.out_dir / (Path(path).stem + ".judged.jsonl")
        with open(dst, "w") as f:
            for t in judged:
                f.write(json.dumps(t) + "\n")
        print(f"judged {len(judged)} transcripts -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
