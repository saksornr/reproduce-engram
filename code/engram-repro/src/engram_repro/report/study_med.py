"""Compare Study-Med GRPO with archived and matched controls on the frozen split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from engram_repro.eval.metrics import summarize
from engram_repro.grade.rules import classify, grade, load_tasks
from engram_repro.report.build import jl, probe_score, table
from engram_repro.report.continuation import audited_rows


def develop(paths: list[Path], expected: set[str], tasks: dict, *, use_judge: bool = False) -> list[dict]:
    scores = []
    for path in paths:
        rows = jl(path)
        if len(rows) != len(expected) or {r["task_id"] for r in rows} != expected:
            raise ValueError(f"Incomplete development set in {path}")
        results = [grade(tasks[row["task_id"]], row["answer"]) for row in rows]
        usable = [g for g in results if g["mean_positive"] is not None]
        stats = summarize(rows, tasks)
        record = {"run": path.parent.name, "tasks": len(rows), "rule_gradable": len(usable),
                  "mean_criteria_pass": stats["mean_criteria_pass"], "all_pass": stats["all_pass"],
                  "fully_correct": sum(g["mean_positive"] == 1 and g["precision_ok"] and not g["dump"] for g in usable),
                  "precision_ok": sum(g["precision_ok"] and not g["dump"] for g in usable),
                  "tool_calls": sum(r.get("n_tool_calls", 0) for r in rows),
                  "native_formats": sum(r["native_format"] for r in rows)}
        if use_judge:
            judged = audited_rows(path.parent / "judged" / (path.stem + ".judged.jsonl"), tasks, expected, require_all=True)
            verdicts = summarize(judged, tasks, "judge")
            record.update(judge_mean=verdicts["mean_criteria_pass"], judge_all=verdicts["all_pass"])
        scores.append(record)
    return scores


def summarize_rows(rows: list[dict], tasks: dict, expected: int, label: str) -> dict:
    verdicts = [list(r["judge"].values()) for r in rows]
    precision = []
    for row in rows:
        for criterion in tasks[row["task_id"]]["criteria"]:
            rule = classify(criterion)
            if rule is not None and rule.kind == "precision":
                precision.append(row["judge"][criterion["id"]])
    return {"model": label, **summarize(rows, tasks, "judge"),
            "mean_criteria_all_80": sum(sum(v) / len(v) for v in verdicts) / expected,
            "all_pass_all_80": sum(map(all, verdicts)) / expected,
            "all_pass_tasks": sum(map(all, verdicts)),
            "one_criterion_short": sum(v.count(False) == 1 for v in verdicts),
            "precision_passed": sum(precision), "precision_total": len(precision),
            "tool_calls": sum(r.get("n_tool_calls", 0) for r in rows),
            "native_formats": sum(r.get("native_format", False) or False for r in rows)
            if all(r.get("native_format") is not None for r in rows) else None,
            "judge_parse_failures": sum(
                why.startswith("unparseable judge output:") for r in rows for why in r["judge_reasoning"].values())}


def rollout_summary(rollouts):
    return {"count": len(rollouts), "formatted": sum(r["formatted"] for r in rollouts),
            "empty": sum(not r["answer"].strip() for r in rollouts), "dumps": sum(r["dump"] for r in rollouts),
            "mean_coverage": mean(r["rubric_coverage"] for r in rollouts),
            "mean_false_positive_share": mean(r["false_positive_rate"] for r in rollouts),
            "complete_evidence": sum(r["complete_evidence"] for r in rollouts)}


def build(root: Path, candidates: list[str], follow_up: bool) -> None:
    runs_root = root / "runs"
    initial = runs_root / "grpo-study-med"
    run = runs_root / "grpo-study-med-research" if follow_up else initial
    development = json.loads((run / "development.json").read_text())
    step = development["selected_step"]
    harness = development["harness"]
    expected_ids = (root / "engram-repro/splits/eval.txt").read_text().split()[:80]
    expected = set(expected_ids)
    if len(expected) != 80:
        raise ValueError("Expected 80 distinct frozen held-out tasks")
    tasks = load_tasks(root / "data/tasks")
    prior = root / "artifacts/ch-runs"
    qwen_base = prior / "final/judged/qwen3.5-4b.eval.judged.jsonl"
    runs = [("Qwen3.5-4B base, archived tools", qwen_base, False),
            ("Study-High + GRPO, archived tools", judged_path(root, "grpo-study-high"), True),
            ("LoRA study with replay + GRPO, archived tools", judged_path(root, "grpo-study-replay"), True)]
    labels = {"study-med-indexed-control": "Study-Med, indexed tools", "qwen35-indexed-control": "Qwen3.5-4B, indexed tools"}
    runs.extend((labels[name], judged_path(root, name), True) for name in candidates)
    if follow_up:
        runs.append(("Study-Med + initial GRPO at step 12", judged_path(root, initial.name), True))
    description = "Study-Med + research GRPO" if follow_up else "Study-Med + GRPO"
    runs.append((f"{description} at step {step}, indexed tools", judged_path(root, run.name), True))
    scores = [summarize_rows(audited_rows(path, tasks, expected, require_all=require_all), tasks, 80, label)
              for label, path, require_all in runs]
    probes = jl(run / f"{run.name}.probes.jsonl")
    frozen = jl(prior / "agents/probes.jsonl") + jl(prior / "agents/fig7.jsonl")
    if [{k: v for k, v in row.items() if k not in {"model", "response"}} for row in probes] != frozen:
        raise ValueError("Probes differ from the frozen probe sequence")
    recall = probe_score(probes)
    recall_80 = probe_score([row for row in probes if row.get("task_id") in expected])
    rollouts = jl(run / "rollouts.0.jsonl")
    timing = [json.loads(line) for line in (run / "training.log").read_text().splitlines()
              if line.startswith('{"optimizer_step":')]
    start_step = 2 if follow_up else 0
    if not timing or len(rollouts) != 16 * (timing[-1]["optimizer_step"] - start_step):
        raise ValueError("Optimizer steps and recorded rollouts do not match")
    training = {"start_step": start_step, "steps": timing[-1]["optimizer_step"],
                "median_step_seconds": median(r["wall_seconds"] for r in timing),
                "overall": rollout_summary(rollouts), "first_five_steps": rollout_summary(rollouts[:80]),
                "last_five_steps": rollout_summary(rollouts[-80:]), "steps_timing": timing}
    if follow_up:
        training.update({"mean_retrieval_recall": mean(r["retrieval_recall"] for r in rollouts),
                         "mean_retrieval_precision": mean(r["retrieval_precision"] for r in rollouts),
                         "rollouts_with_tool_calls": sum(bool(r["tool_calls"]) for r in rollouts)})
    adapter = root / "checkpoints" / run.name / f"checkpoint-{step}" / "adapter_model.safetensors"
    with adapter.open("rb") as fp:
        adapter_sha256 = hashlib.file_digest(fp, "sha256").hexdigest()
    records = {"frozen_task_ids": expected_ids, "adapter_sha256": adapter_sha256, "agent": scores, "training": training,
               "development": development, "closed_book": recall, "closed_book_80": recall_80}
    (run / "metrics.json").write_text(json.dumps(records, indent=2) + "\n")

    comparison = table(scores, [
        ("Model", lambda r: r["model"]), ("Judged", lambda r: str(r["n"])),
        ("Mean criteria pass", lambda r: f"{r['mean_criteria_all_80']:.2%}"),
        ("All-pass", lambda r: f"{r['all_pass_all_80']:.2%} ({r['all_pass_tasks']}/80)"),
        ("Native format", lambda r: "—" if r["native_formats"] is None else f"{r['native_formats']}/80"),
        ("Tokens/query", lambda r: f"{r['tokens_per_query']:,}"), ("Points/100k", lambda r: f"{r['pts_per_100k']:.2f}"),
    ])
    development_columns = [
        ("Run", lambda r: r["run"]), ("Rule mean", lambda r: f"{r['mean_criteria_pass']:.2%}"),
        ("Fully correct with precision", lambda r: f"{r['fully_correct']}/{r['rule_gradable']}"),
        ("Native format", lambda r: f"{r['native_formats']}/{r['tasks']}"),
    ]
    if development.get("judge_selection"):
        development_columns += [("Judge mean", lambda r: f"{r['judge_mean']:.2%}"),
                                ("Judge all-pass", lambda r: f"{r['judge_all']:.2%}"),
                                ("Tool calls", lambda r: str(r["tool_calls"]))]
    development_table = table(development["candidates"], development_columns)
    baseline, selected = scores[0], scores[-1]
    deltas = []
    for match in [baseline, *scores[3:-1]]:
        mean_delta = 100 * (selected["mean_criteria_all_80"] - match["mean_criteria_all_80"])
        all_delta = 100 * (selected["all_pass_all_80"] - match["all_pass_all_80"])
        deltas.append(f"- Against {match['model']}, mean criteria pass changed by {mean_delta:+.2f} percentage points and all-pass by {all_delta:+.2f} points.")
    first, last = training["first_five_steps"], training["last_five_steps"]
    old = (initial / "report.md" if follow_up else runs_root / "report.md").read_text()
    resumed = "Resuming from step 2 with indexed search and file reading." in (run / "training.log").read_text()
    training_tools = (" After step 2, training resumed from that saved checkpoint with indexed search and file "
                      "reading as its two tools, following repeated slow shell calls in the initial rollouts.") if resumed else ""
    if follow_up:
        count = training["steps"] - start_step
        training_method = (f"The follow-up resumed from checkpoint 2 of the original Study-Med GRPO run and ran {count} "
                           f"additional updates on one H100. The reward increases the weight of the earlier evidence "
                           f"score, gives 0.03 independent format credit, and gives additional credit for retrieving rubric-relevant "
                           f"matters through the search and read tools. Retrieval credit comes from those tool results. "
                           f"The follow-up sampled {len(rollouts)} new rollouts on the same 88 training tasks. "
                           f"Tool calls occurred in {training['rollouts_with_tool_calls']} rollouts, with "
                           f"{training['mean_retrieval_recall']:.1%} mean rubric-matter retrieval recall.")
    else:
        training_method = (f"The training run completed {training['steps']} GRPO steps on one H100 with a rank-16 LoRA "
                           f"adapter. Each step sampled 16 rollouts from the 88 tasks with a usable rule-based reward. "
                           f"Median optimizer step time was {training['median_step_seconds']:.1f} seconds. The new reward gives "
                           f"separate credit for the required structure, scales evidence credit by precision, and rewards complete "
                           f"coverage with no disallowed matters. An answer-only prompt provides a final turn after tool use or "
                           f"missing headings.{training_tools}")
    if harness == "review":
        harness_detail = ("The new runs use a raw-document SQLite index. The policy verifies one matter at a time "
                          "from excerpts retrieved using the task title and instructions, then writes its answer from "
                          "the verified evidence. Tokens/query includes every verification request.")
    else:
        tools = "search and read" if harness == "typed" else "search, read, and the original shell"
        harness_detail = (f"The new runs use raw-document SQLite search, 14 initial excerpts, a six-turn research "
                          f"budget and an answer-only recovery turn. They expose {tools}.")
    research_note = (" The selected adapter answered from the initial excerpts across all 80 tasks and made zero "
                     "additional tool calls.") if selected["tool_calls"] == 0 else (
                         f" The selected adapter made {selected['tool_calls']} additional tool calls across the 80 tasks.")
    title = "Calderwood & Harkness Study-Med evidence-search follow-up" if follow_up else "Calderwood & Harkness Study-Med and GRPO"
    if follow_up:
        selection_note = (f"The outcome and tool traces of the initial run motivated the revised reward. The follow-up "
                          f"checkpoint was selected at step {step} using the 19 development tasks, before scoring its 80 "
                          f"held-out transcripts. The same Qwen4 grader scored the development answers. Selection prioritized "
                          f"development all-pass, then mean criteria pass and native format.")
    else:
        selection_note = (f"The checkpoint was selected at step {step} before scoring the frozen held-out set. Selection used "
                          f"the 19 development tasks reserved from the existing training split. It prioritized fully correct "
                          f"rule-graded answers with good precision, followed by mean rule criteria and native format. "
                          f"The rule grader covers a subset of the full benchmark rubric.")
    section = f"""# {title}

## Held-out accuracy

{comparison}

{chr(10).join(deltas)}

All rows use the original 80 held-out task IDs. The archived base ran 76 of 80, and the four missing tasks count as failures. On its 76 observed episodes it scored {baseline['mean_criteria_pass']:.2%} mean criteria pass and {baseline['all_pass']:.2%} all-pass. Tokens/query and points per 100k use the observed transcripts. {harness_detail}{research_note} The harness can add the requested headings around model text. Native format counts answers that contained both headings before this cleanup. The archived runs used the original 32-turn shell and read harness. The identical local Qwen4-35B-A3B-FP8 grader supplied rubric verdicts. The new adapter run had {selected['judge_parse_failures']} unparseable criterion verdicts after retries.

The selected adapter passed {selected['precision_passed']} of {selected['precision_total']} qualifying-set precision checks. It fell one criterion short of all-pass on {selected['one_criterion_short']} tasks.

## Training and checkpoint selection

Study-Med is the 240-step checkpoint at `saksornr/Qwen3.5-4B-LawFirm-Study-240steps` revision `7a1feeaea6ef56e838027f995afe3b6d801e6c65`. {training_method}

The first five steps produced {first['formatted']}/{first['count']} correctly formatted answers with {first['mean_coverage']:.1%} mean rule coverage. The last five produced {last['formatted']}/{last['count']} correctly formatted answers with {last['mean_coverage']:.1%} mean rule coverage. Mean disallowed-matter share moved from {first['mean_false_positive_share']:.1%} to {last['mean_false_positive_share']:.1%}. Each training block uses different sampled tasks, so these are rollout diagnostics.

{development_table}

{selection_note}

## Closed-book recall

On the {len(probes):,} frozen closed-book probes, the selected adapter reached {recall['yes_acc']:.1%} yes accuracy, {recall['no_acc']:.1%} no accuracy, and {recall['balanced']:.1%} balanced accuracy. The archived Study-Med checkpoint reached 18.5% yes accuracy and 41.7% balanced accuracy. Balanced accuracy was {recall_80['balanced']:.1%} on the probes associated with the 80 agent tasks.

## Earlier experiments

"""
    (run / "report.md").write_text(section + old)


def judged_path(root: Path, name: str) -> Path:
    return root / "runs" / name / "judged" / f"{name}.eval.judged.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", nargs="+", type=Path)
    parser.add_argument("--harness", choices=("indexed", "typed", "review"), default="typed")
    parser.add_argument("--follow-up", action="store_true")
    parser.add_argument("--judge-development", action="store_true")
    parser.add_argument("--controls", nargs="*", default=["study-med-indexed-control"])
    args = parser.parse_args()
    if args.development:
        tasks = load_tasks(args.root / "data/tasks")
        first = args.root / "runs/grpo-study-med"
        run = args.root / "runs/grpo-study-med-research" if args.follow_up else first
        ids = set((first / "dev.txt").read_text().split())
        scores = develop(args.development, ids, tasks, use_judge=args.judge_development)
        prefix = "study-med-research-dev-step-" if args.follow_up else "study-med-dev-step-"
        trained = [r for r in scores if r["run"].startswith(prefix)]
        key_names = ("judge_all", "judge_mean") if args.judge_development else ("fully_correct", "mean_criteria_pass")
        best = max(trained, key=lambda r: (r[key_names[0]], r[key_names[1]], r["native_formats"],
                                          int(r["run"].rsplit("-", 1)[-1])))
        selected = int(best["run"].rsplit("-", 1)[-1])
        selection = {"selected_step": selected, "harness": args.harness, "candidates": scores,
                     "judge_selection": args.judge_development}
        (run / "development.json").write_text(json.dumps(selection, indent=2) + "\n")
        print(json.dumps(selection, indent=2))
    else:
        build(args.root, args.controls, args.follow_up)


if __name__ == "__main__":
    main()
