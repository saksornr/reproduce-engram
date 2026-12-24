"""Closed-book knowledge probes (Post 1 Fig 6) and tool-output prediction probes (Fig 7).

build:  for each eval task the 35B-A3B rewrites the request as a yes/no predicate + 1-3 single-hop
        sub-predicates (JSON). Labels come ONLY from the rubric:
          yes-probes: each qualifying matter (rule kind "matter") x (full predicate + sub-predicates)
          no-probes : an equal number of matters outside the precision allow-list, full predicate only
          list probe: "Which matters ...?" scored by recall over the qualifying matters
fig7:   commands with ground-truth output computed on the workspace.
run:    ask a model each probe with "Answer purely from memory, without using any tools."
score:  balanced accuracy = mean(yes-acc, no-acc); list recall; Fig 7 exact line-match rate.

    python -m engram_repro.study.probes build --base-url URL --split splits/eval.txt --out data/probes.jsonl
    python -m engram_repro.study.probes fig7 --workspace /workspace --out data/fig7.jsonl
    python -m engram_repro.study.probes run --base-url URL --model M --preset qwen35-nothink \
        --probes data/probes.jsonl data/fig7.jsonl --out runs/x.probes.jsonl
    python -m engram_repro.study.probes score runs/x.probes.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from engram_repro.env.prompts import CLOSED_BOOK_PROMPT
from engram_repro.grade.rules import MATTER_RE, classify, load_tasks

REWRITE_PROMPT = """Rewrite this law-firm research request as a yes/no question about ONE matter, using the
placeholder {{M}} for the matter id, plus 1 to 3 simpler single-hop yes/no sub-questions (also using {{M}})
whose answers must all be "yes" for the matter to qualify.

Request: {request}

Respond with JSON only: {{"full": "...", "subs": ["...", "..."], "list": "Which of our matters ...?"}}"""

YESNO_SUFFIX = " Answer with yes or no first, then at most one sentence."


def _json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def all_matters(tasks: dict) -> list[str]:
    ids = set()
    for t in tasks.values():
        for c in t["criteria"]:
            ids.update(MATTER_RE.findall(c["match_criteria"]))
    return sorted(ids)


def build(client, model: str, tasks: dict, split: list[str], seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    universe = all_matters(tasks)

    def rewrite(tid):
        req = tasks[tid]["instructions"].split("\n\nOutput:")[0]
        for _ in range(3):
            r = client.chat.completions.create(model=model, temperature=0.0, max_tokens=800,
                                               messages=[{"role": "user", "content": REWRITE_PROMPT.format(request=req)}],
                                               extra_body={"reasoning_effort": "none"})
            d = _json(r.choices[0].message.content)
            if d and "{M}" in d.get("full", ""):
                d["subs"] = [s for s in d.get("subs", []) if "{M}" in s][:3]
                return tid, d
        return tid, None

    with ThreadPoolExecutor(32) as ex:
        rewrites = dict(ex.map(rewrite, split))
    probes = []
    for tid in split:
        d = rewrites.get(tid)
        if not d:
            continue
        rules = [classify(c) for c in tasks[tid]["criteria"]]
        pos = sorted({r.matter for r in rules if r and r.kind == "matter"})
        allow = set().union(*[r.allow for r in rules if r and r.kind == "precision"]) if any(
            r and r.kind == "precision" for r in rules) else set(pos)
        if not pos:
            continue
        for m in pos:
            for kind, q in [("full", d["full"])] + [("sub", s) for s in d["subs"]]:
                probes.append({"task_id": tid, "type": "yesno", "kind": kind, "matter": m, "label": "yes",
                               "question": q.replace("{M}", m) + YESNO_SUFFIX})
        n_yes = sum(1 for p in probes if p["task_id"] == tid)
        negs = [m for m in universe if m not in allow]
        for m in rng.sample(negs, min(n_yes, len(negs))):
            probes.append({"task_id": tid, "type": "yesno", "kind": "full", "matter": m, "label": "no",
                           "question": d["full"].replace("{M}", m) + YESNO_SUFFIX})
        if d.get("list"):
            probes.append({"task_id": tid, "type": "list", "gold": pos,
                           "question": d["list"] + " List the matter ids."})
    return probes


FIG7_TEMPLATES = [
    "ls /workspace/matters/{m}",
    "ls /workspace/matters/{m}/* | head -12",
    "rg -l -i 'engagement letter' /workspace/matters/{m} | sort | head -8",
    "head -3 \"$(ls -d /workspace/matters/{m}/*/* | head -1)\"",
]


def build_fig7(workspace: str, n: int = 50, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    matters = sorted(p.name for p in (Path(workspace) / "matters").iterdir())
    out = []
    for i in range(n):
        m = rng.choice(matters)
        cmd = FIG7_TEMPLATES[i % len(FIG7_TEMPLATES)].format(m=m)
        real = cmd.replace("/workspace", workspace)
        res = subprocess.run(["bash", "-c", real], capture_output=True, text=True, timeout=30).stdout
        res = res.replace(workspace, "/workspace").strip()
        if res:
            out.append({"type": "fig7", "matter": m, "command": cmd, "gold": res,
                        "question": f"Respond exactly as if I ran this command in the firm's document system, "
                                    f"nothing else.\n\n{cmd}"})
    return out


def run(client, model: str, preset: dict, probes: list[dict], concurrency: int = 128) -> list[dict]:
    def ask(p):
        r = client.chat.completions.create(
            model=model, temperature=preset.get("temperature", 0.7), top_p=preset.get("top_p", 0.8),
            max_tokens=1024 if p["type"] != "yesno" else 128, extra_body=preset.get("extra_body", {}),
            messages=[{"role": "system", "content": CLOSED_BOOK_PROMPT}, {"role": "user", "content": p["question"]}])
        return {**p, "response": r.choices[0].message.content or ""}

    with ThreadPoolExecutor(concurrency) as ex:
        return list(ex.map(ask, probes))


def score(rows: list[dict]) -> dict:
    yes = [r for r in rows if r["type"] == "yesno" and r["label"] == "yes"]
    no = [r for r in rows if r["type"] == "yesno" and r["label"] == "no"]

    def said_yes(r):
        return re.match(r"\W*yes\b", r["response"].strip(), re.I) is not None

    def said_no(r):
        return re.match(r"\W*no\b", r["response"].strip(), re.I) is not None

    yes_acc = sum(map(said_yes, yes)) / len(yes) if yes else None
    no_acc = sum(map(said_no, no)) / len(no) if no else None
    lists = [r for r in rows if r["type"] == "list"]
    rec = [len(set(MATTER_RE.findall(r["response"])) & set(r["gold"])) / len(r["gold"]) for r in lists if r["gold"]]
    f7 = [r for r in rows if r["type"] == "fig7"]

    def f7score(r):
        gold = r["gold"].splitlines()
        pred = re.sub(r"^```\w*\n|```$", "", r["response"].strip(), flags=re.M).strip().splitlines()
        return sum(a.strip() == b.strip() for a, b in zip(gold, pred)) / len(gold)

    return {
        "n_yes": len(yes), "n_no": len(no),
        "yes_acc": yes_acc, "no_acc": no_acc,
        "balanced_acc": (yes_acc + no_acc) / 2 if yes and no else None,
        "list_recall": sum(rec) / len(rec) if rec else None,
        "fig7_line_match": sum(map(f7score, f7)) / len(f7) if f7 else None,
        "fig7_exact": sum(f7score(r) == 1.0 for r in f7) / len(f7) if f7 else None,
    }


def main(argv: list[str] | None = None) -> int:
    from openai import OpenAI

    from engram_repro.eval.run_eval import PRESETS

    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--base-url", required=True)
    b.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    b.add_argument("--split", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    f = sp.add_parser("fig7")
    f.add_argument("--workspace", default="/workspace")
    f.add_argument("--out", type=Path, required=True)
    r = sp.add_parser("run")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--label", default=None)
    r.add_argument("--preset", required=True)
    r.add_argument("--probes", nargs="+", required=True)
    r.add_argument("--out", type=Path, required=True)
    s = sp.add_parser("score")
    s.add_argument("files", nargs="+")
    for x in (b, r):
        x.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    a = ap.parse_args(argv)

    if a.cmd == "build":
        tasks = load_tasks(a.tasks.expanduser())
        probes = build(OpenAI(base_url=a.base_url, api_key="EMPTY"), a.model, tasks, a.split.read_text().split())
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(p) + "\n" for p in probes))
        n_yes = sum(p.get("label") == "yes" for p in probes)
        n_no = sum(p.get("label") == "no" for p in probes)
        print(json.dumps({"probes": len(probes), "tasks": len({p["task_id"] for p in probes}),
                          "yes_share": round(n_yes / max(n_yes + n_no, 1), 3)}))
    elif a.cmd == "fig7":
        rows = build_fig7(a.workspace)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(p) + "\n" for p in rows))
        print(json.dumps({"fig7_probes": len(rows)}))
    elif a.cmd == "run":
        probes = [json.loads(line) for pth in a.probes for line in open(pth) if line.strip()]
        rows = run(OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=600), a.model, PRESETS[a.preset], probes)
        for row in rows:
            row["model"] = a.label or a.model
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(json.dumps({"model": a.label or a.model, **score(rows)}))
    else:
        for pth in a.files:
            rows = [json.loads(line) for line in open(pth) if line.strip()]
            print(json.dumps({"file": pth, **score(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
