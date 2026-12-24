"""Audit and report the Study-High continuation over the frozen C&H artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from engram_repro.eval.behavior import summarize as behavior
from engram_repro.eval.metrics import summarize
from engram_repro.grade.rules import load_tasks
from engram_repro.report.build import jl, probe_score, table


def audited_rows(path: Path, tasks: dict, expected: set[str], *, require_all: bool) -> list[dict]:
    rows = jl(path)
    seen = {row["task_id"] for row in rows}
    if len(rows) != len(seen) or seen - expected or (require_all and seen != expected):
        raise ValueError(f"{path}: expected {len(expected)} frozen tasks, found {len(seen)} unique tasks")
    for row in rows:
        criteria = {criterion["id"] for criterion in tasks[row["task_id"]]["criteria"]}
        if set(row["judge"]) != criteria or not all(isinstance(verdict, bool) for verdict in row["judge"].values()):
            raise ValueError(f"{path}: incomplete judge verdicts for task {row['task_id']}")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--previous", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--label", default="Study-High + GRPO")
    a = ap.parse_args(argv)

    expected = set(a.split.read_text().split()[:80])
    if len(expected) != 80:
        raise ValueError("Expected 80 distinct held-out tasks")
    tasks = load_tasks(a.tasks)
    baselines = a.previous / "final/judged"
    comparisons = [
        ("Qwen3.5-4B base", baselines / "qwen3.5-4b.eval.judged.jsonl", False),
        ("Study-High", baselines / "study-high.eval.judged.jsonl", False),
        (a.label, a.run / f"judged/{a.run.name}.eval.judged.jsonl", True),
    ]
    scores = []
    for label, path, require_all in comparisons:
        rows = audited_rows(path, tasks, expected, require_all=require_all)
        judged = summarize(rows, tasks, "judge")
        scores.append({
            "model": label, **judged, "rules": summarize(rows, tasks), "behavior": behavior(rows, tasks),
            "mean_criteria_all_80": sum(sum(r["judge"].values()) / len(r["judge"]) for r in rows) / 80,
            "all_pass_all_80": sum(all(r["judge"].values()) for r in rows) / 80,
            "judge_parse_failures": sum(
                why.startswith("unparseable judge output:") for row in rows for why in row["judge_reasoning"].values()
            ),
        })

    frozen = jl(a.previous / "agents/probes.jsonl") + jl(a.previous / "agents/fig7.jsonl")
    probes = jl(a.run / f"{a.run.name}.probes.jsonl")
    if [{k: v for k, v in row.items() if k not in ("model", "response")} for row in probes] != frozen:
        raise ValueError("Closed-book responses do not match the frozen probe sequence")
    recall = probe_score(probes)
    recall_80 = probe_score([row for row in probes if row.get("task_id") in expected])
    training_log = (a.run / "training.log").read_text()
    timing = [json.loads(line) for line in training_log.splitlines() if line.startswith('{"optimizer_step":')]
    rollouts = jl(a.run / "rollouts.0.jsonl")
    if not timing or not rollouts:
        raise ValueError("No completed optimizer steps or recorded rollouts")
    training = {
        "steps": timing[-1]["optimizer_step"], "rollouts": len(rollouts),
        "formatted": sum(r["formatted"] for r in rollouts),
        "median_step_seconds": median(row["wall_seconds"] for row in timing), "step_timings": timing,
    }
    (a.run / "metrics.json").write_text(json.dumps({
        "training": training, "agent": scores, "closed_book": recall, "closed_book_80": recall_80,
        "frozen_task_count": len(expected),
    }, indent=2) + "\n")

    def number(key):
        def render(row):
            value = row[key]
            return f"{value:.4f}" if value is not None else "–"

        return render

    metrics_table = table(scores, [
        ("Model", lambda row: row["model"]), ("Judged", lambda row: str(row["n"])),
        ("Mean criteria", number("mean_criteria_pass")), ("All-pass", number("all_pass")),
        ("Mean across 80", number("mean_criteria_all_80")), ("All-pass across 80", number("all_pass_all_80")),
        ("Tokens/query", lambda row: f"{row['tokens_per_query']:,}"), ("Points/100k", number("pts_per_100k")),
        ("USD/query proxy", number("usd_per_query")),
    ])
    behavior_cols = [
        ("First targeted search", "first_call_targeted_search"), ("First message names gold", "first_msg_mentions_gold"),
        ("New filter terms per run", "new_filter_terms_per_rollout"),
        ("Matters per search", "unique_matters_per_search"), ("Turns to first gold", "turns_to_first_gold"),
    ]
    behavior_table = table([{"model": row["model"], **row["behavior"]} for row in scores], [
        ("Model", lambda row: row["model"]), *[(title, number(key)) for title, key in behavior_cols],
    ])
    base, _, current = scores
    delta_mean = current["mean_criteria_pass"] - base["mean_criteria_pass"]
    delta_all = current["all_pass"] - base["all_pass"]
    budget_note = (
        " The first two steps used TRL's native tool stop. From step 3, a rollout still requesting a tool at the budget "
        "received the evaluation harness's final-answer prompt."
        if "with the answer-only budget turn" in training_log else ""
    )
    if a.run.name == "grpo-study-high" and training["formatted"] == 0:
        budget_note += " The pilot stopped at checkpoint 4 after the rollouts continued to miss the required answer format."
    start = (
        "the saved Study-High checkpoint" if a.run.name == "grpo-study-high"
        else "the fallback LoRA study model trained on 288 saved study examples and 192 tool-use replay windows"
    )
    continuation = f"""
## {a.label} continuation

Synchronous GRPO trained a rank-16 LoRA adapter on {start}. Each optimizer step sampled 16 rollouts with an eight-turn tool budget. The reward used the existing rubric rules, the 0.1 token penalty, and a 0.03 format bonus gated by the precision check.{budget_note}

The run reached {training['steps']} optimizer steps. Across {training['rollouts']} sampled trajectories, {training['formatted']} produced the requested format. The median step time was {training['median_step_seconds']:.1f} seconds on one H100.

### Held-out accuracy and efficiency

{metrics_table}

The GRPO run changed mean criteria pass by {100 * delta_mean:+.2f} percentage points and all-pass by {100 * delta_all:+.2f} points against the stored untrained 4B results on judged transcripts. The 80-task columns count prior missing transcripts as failures. The agent retained the 32-turn and 48,000-token budgets. The serving context was 65,536 tokens so a final-answer request could follow a tool result that crossed the agent's context limit. Token and cost estimates use the same local metrics function for all rows. Dollar amounts use the report's API-price proxy.

The same local Qwen4-35B-A3B-FP8 judge supplied all rubric verdicts for the new run. It returned {current['judge_parse_failures']} unparseable criterion judgments after retries.

### Search behavior (Figure 4)

{behavior_table}

### Closed-book recall (Figures 6 and 7)

On the {len(probes):,} frozen probes, GRPO had {recall['yes_acc']:.1%} yes accuracy, {recall['no_acc']:.1%} no accuracy, and {recall['balanced']:.1%} balanced accuracy. The saved Study-High yes accuracy was 27.2%. For probes tied to the 80 agent tasks, GRPO had {recall_80['yes_acc']:.1%} yes accuracy and {recall_80['balanced']:.1%} balanced accuracy. Figure 7 line match was {recall['fig7_line']:.1%} and exact match was {recall['fig7_exact']:.1%}.
"""
    (a.run / "report.md").write_text((a.previous / "report.md").read_text().rstrip() + "\n" + continuation)
    print(a.run / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
