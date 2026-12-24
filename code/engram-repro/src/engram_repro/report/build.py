"""Build the final report (markdown) from your-name/ch-runs.

    python -m engram_repro.report.build --out report.md
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

from engram_repro.eval.behavior import summarize as behaviour
from engram_repro.eval.metrics import summarize
from engram_repro.grade.adversarial import agreement
from engram_repro.grade.rules import load_tasks


def jl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def yesno(r: str) -> str | None:
    """First yes/no word in the response (models often lead with a sentence)."""
    m = re.search(r"\b(yes|no)\b", (r or "").lower())
    return m.group(1) if m else None


def probe_score(rows):
    yes = [r for r in rows if r["type"] == "yesno" and r["label"] == "yes"]
    no = [r for r in rows if r["type"] == "yesno" and r["label"] == "no"]
    ya = sum(yesno(r["response"]) == "yes" for r in yes) / max(len(yes), 1)
    na = sum(yesno(r["response"]) == "no" for r in no) / max(len(no), 1)
    f7 = [r for r in rows if r["type"] == "fig7"]

    def f7s(r):
        g = r["gold"].splitlines()
        p = re.sub(r"^```\w*\n|```$", "", r["response"].strip(), flags=re.M).strip().splitlines()
        return sum(a.strip() == b.strip() for a, b in zip(g, p)) / len(g)

    return {"yes_acc": ya, "no_acc": na, "balanced": (ya + na) / 2,
            "fig7_line": sum(map(f7s, f7)) / max(len(f7), 1), "fig7_exact": sum(f7s(r) == 1 for r in f7) / max(len(f7), 1)}


def table(rows, cols):
    out = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(f(r) for _, f in cols) + " |")
    return "\n".join(out)


def main(argv=None):
    from huggingface_hub import snapshot_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("report.md"))
    ap.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks.expanduser())
    root = Path(snapshot_download("your-name/ch-runs", repo_type="dataset", allow_patterns=["agents/*.jsonl", "final/*.jsonl", "final/judged/*.jsonl"]))
    sub = set(Path("splits/eval.txt").read_text().split()[:80])
    names = {"qwen4-35b-a3b": "Qwen4-35B-A3B (no study)", "qwen3.5-4b": "Qwen3.5-4B (no study)", "study-high": "Qwen3.5-4B + study (High)"}

    # agent results: judge (80-task subset) and rules
    agent_rows = []
    for name, label in names.items():
        jp = root / f"final/judged/{name}.eval.judged.jsonl"
        ep = root / (f"final/{name}.eval.jsonl" if name.startswith("study") else f"agents/{name}.eval.jsonl")
        if not ep.exists():
            continue
        ts = [t for t in jl(ep) if t["task_id"] in sub]
        rules = summarize(ts, tasks, "rules")
        judge = summarize(jl(jp), tasks, "judge") if jp.exists() else {}
        beh = behaviour(ts, tasks)
        agent_rows.append({"label": label, "rules": rules, "judge": judge, "beh": beh, "n": len(ts)})

    probe_rows = []
    for name, label in [("agents/qwen4-35b-a3b", "Qwen4-35B-A3B"), ("agents/qwen3.5-4b", "Qwen3.5-4B base"),
                        ("final/study-low", "Study Low (120 steps)"), ("final/study-med", "Study Med (240 steps)"),
                        ("final/study-high", "Study High (360 steps)")]:
        p = root / f"{name}.probes.jsonl"
        if p.exists():
            probe_rows.append({"label": label, **probe_score(jl(p))})

    agr = {}
    adv = sorted(glob.glob(str(root / "final/judged/*.judged.jsonl")))
    if adv:
        agr = agreement([t for p in adv for t in jl(p)], tasks)

    f = lambda x: "–" if x in (None, "") else (f"{x:.3f}" if isinstance(x, float) else str(x))  # noqa: E731
    md = ["# Results: Engram C&H study reproduction (scaled, $50)", ""]
    md.append("## Agent results on 80 held-out C&H tasks")
    md.append(table(agent_rows, [
        ("Model", lambda r: r["label"]), ("n", lambda r: str(r["n"])),
        ("Mean criteria (judge)", lambda r: f(r["judge"].get("mean_criteria_pass"))),
        ("All-pass (judge)", lambda r: f(r["judge"].get("all_pass"))),
        ("Mean criteria (rules)", lambda r: f(r["rules"].get("mean_criteria_pass"))),
        ("Tokens/query", lambda r: f(r["rules"].get("tokens_per_query"))),
        ("Pts/100k (judge)", lambda r: f(r["judge"].get("pts_per_100k"))),
        ("$/query", lambda r: f(r["rules"].get("usd_per_query")))]))
    md += ["", "## Behaviour (Post 1 Fig 4 analogue)"]
    md.append(table(agent_rows, [
        ("Model", lambda r: r["label"]), ("1st call targeted search", lambda r: f(r["beh"]["first_call_targeted_search"])),
        ("1st msg names gold matter", lambda r: f(r["beh"]["first_msg_mentions_gold"])),
        ("New filter terms/rollout", lambda r: f(r["beh"]["new_filter_terms_per_rollout"])),
        ("Matters/search", lambda r: f(r["beh"]["unique_matters_per_search"])),
        ("Turns to 1st gold", lambda r: f(r["beh"]["turns_to_first_gold"]))]))
    md += ["", "## Closed-book knowledge (Post 1 Fig 6/7 analogues)"]
    md.append(table(probe_rows, [
        ("Model", lambda r: r["label"]), ("Yes-acc (recall of facts)", lambda r: f(r["yes_acc"])),
        ("No-acc", lambda r: f(r["no_acc"])), ("Balanced", lambda r: f(r["balanced"])),
        ("Fig 7 line match", lambda r: f(r["fig7_line"])), ("Fig 7 exact", lambda r: f(r["fig7_exact"]))]))
    md += ["", "## Rule grader vs 35B judge agreement", "```json", json.dumps(agr, indent=1), "```"]
    a.out.write_text("\n".join(md) + "\n")
    print(a.out)


if __name__ == "__main__":
    main()
