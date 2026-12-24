"""Grouped train/eval split of the 250 C&H tasks.

Tasks are linked when their titles are near-duplicates (difflib ratio > 0.75) or their
qualifying-matter sets overlap strongly (Jaccard >= 0.5). Whole connected components are
assigned to one side, greedily balancing to 125/125 (seed 0). Residual matter overlap is
reported in splits/overlap.json rather than hidden: one firm workspace shares facts by design.

Usage: python -m engram_repro.tasks.split [--tasks DIR] [--out splits]
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
from pathlib import Path

from engram_repro.grade.rules import classify, load_tasks

TITLE_SIM = 0.75
JACCARD = 0.5


def qualifying_set(task: dict) -> set[str]:
    out = set()
    for c in task["criteria"]:
        r = classify(c)
        if r is not None and r.kind == "matter":
            out.add(r.matter)
    return out


def components(tasks: dict[str, dict]) -> list[list[str]]:
    ids = sorted(tasks)
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    qs = {i: qualifying_set(tasks[i]) for i in ids}
    titles = {i: tasks[i]["title"].lower() for i in ids}
    for a_i, a in enumerate(ids):
        for b in ids[a_i + 1:]:
            sim = difflib.SequenceMatcher(None, titles[a], titles[b]).ratio()
            qa, qb = qs[a], qs[b]
            jac = len(qa & qb) / len(qa | qb) if qa and qb else 0.0
            if sim > TITLE_SIM or jac >= JACCARD:
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def split(tasks: dict[str, dict], seed: int = 0) -> tuple[list[str], list[str], list[list[str]]]:
    comps = components(tasks)
    rng = random.Random(seed)
    big = [c for c in comps if len(c) > 1]
    singles = [c for c in comps if len(c) == 1]
    rng.shuffle(singles)
    train: list[str] = []
    evl: list[str] = []
    # largest components first, each to the side that currently has fewer tasks
    for c in big + singles:
        (evl if len(evl) < len(train) else train).extend(c)
    return sorted(train), sorted(evl), comps


def overlap(tasks: dict[str, dict], train: list[str], evl: list[str]) -> dict:
    tr = set().union(*(qualifying_set(tasks[t]) for t in train))
    ev = set().union(*(qualifying_set(tasks[t]) for t in evl))
    max_sim = []
    for e in evl:
        best = max(difflib.SequenceMatcher(None, tasks[e]["title"].lower(), tasks[t]["title"].lower()).ratio() for t in train)
        max_sim.append(best)
    return {
        "eval_qualifying_matters": len(ev),
        "also_train_answers": len(ev & tr),
        "share_eval_matters_in_train_answers": round(len(ev & tr) / max(len(ev), 1), 3),
        "eval_tasks_with_title_sim_gt_0.75": sum(s > TITLE_SIM for s in max_sim),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    ap.add_argument("--out", type=Path, default=Path("splits"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks.expanduser())
    train, evl, comps = split(tasks, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train.txt").write_text("\n".join(train) + "\n")
    (a.out / "eval.txt").write_text("\n".join(evl) + "\n")
    ov = overlap(tasks, train, evl)
    ov.update({"train": len(train), "eval": len(evl), "components": len(comps),
               "largest_components": [len(c) for c in comps[:5]], "seed": a.seed})
    (a.out / "overlap.json").write_text(json.dumps(ov, indent=2) + "\n")
    print(json.dumps(ov))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
