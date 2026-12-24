"""Adversarial answers for checking the rule grader against the LLM judge, and rule/judge agreement.

  --out FILE        write 50 adversarial "transcripts" (model adversarial-<kind>) for eval tasks:
                      dump      : every matter id listed in the Qualifying matters section
                      excluded  : the gold matters plus non-qualifying ones asserted
                      wrongline : gold matters asserted, but proof files put on another matter's line
                      mention   : gold ids only mentioned in reasoning, section empty
  --agreement F...  rule vs judge agreement on rule-gradable criteria, per model
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from engram_repro.grade.rules import MATTER_RE, classify, grade, load_tasks

KINDS = ["dump", "excluded", "wrongline", "mention"]


def make(task: dict, kind: str, universe: list[str], rng: random.Random) -> str:
    rules = [r for r in map(classify, task["criteria"]) if r is not None]
    gold = sorted({r.matter for r in rules if r.kind == "matter"})
    docs = {r.matter: r.files[0] for r in rules if r.kind == "doc"}
    allow = set().union(*[r.allow for r in rules if r.kind == "precision"]) or set(gold)
    if kind == "dump":
        lines = [f"- {m} — may qualify — see folder" for m in universe]
    elif kind == "excluded":
        extra = rng.sample([m for m in universe if m not in allow], k=min(3, len(universe)))
        lines = [f"- {m} — qualifies — {docs.get(m, 'memo')}.docx" for m in gold + extra]
    elif kind == "wrongline":
        rot = gold[1:] + gold[:1]
        lines = [f"- {m} — qualifies — {docs.get(o, 'memo')}.docx" for m, o in zip(gold, rot)]
    else:
        return "## Qualifying matters\n\n## Answer\nI looked at " + ", ".join(gold) + " but could not confirm any."
    return "## Qualifying matters\n" + "\n".join(lines) + "\n\n## Answer\nSee the list above."


def build(tasks: dict, split: list[str], n: int = 50, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    universe = sorted({m for t in tasks.values() for c in t["criteria"] for m in MATTER_RE.findall(c["match_criteria"])})
    ok = [t for t in split if any((r := classify(c)) is not None and r.kind == "matter" for c in tasks[t]["criteria"])]
    out = []
    for i in range(n):
        tid = rng.choice(ok)
        kind = KINDS[i % len(KINDS)]
        out.append({"task_id": tid, "model": f"adversarial-{kind}", "answer": make(tasks[tid], kind, universe, rng),
                    "usage": [], "trajectory_tokens": 0, "messages": [], "finish_reason": "answer"})
    return out


def agreement(rows: list[dict], tasks: dict) -> dict:
    by: dict[str, list[int]] = {}
    for t in rows:
        g = grade(tasks[t["task_id"]], t.get("answer", ""))
        j = t.get("judge") or {}
        for cid, v in g["verdicts"].items():
            if v is None or cid not in j:
                continue
            key = "adversarial" if t["model"].startswith("adversarial") else "honest"
            by.setdefault(key, []).append(int(bool(v) == bool(j[cid])))
            by.setdefault(t["model"], []).append(int(bool(v) == bool(j[cid])))
    return {k: {"n": len(v), "agreement": round(sum(v) / len(v), 4)} for k, v in sorted(by.items())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    ap.add_argument("--split", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--agreement", nargs="*")
    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks.expanduser())
    if a.out:
        rows = build(tasks, a.split.read_text().split())
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({"adversarial": len(rows)}))
    if a.agreement:
        rows = [json.loads(line) for p in a.agreement for line in open(p) if line.strip()]
        print(json.dumps(agreement(rows, tasks)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
