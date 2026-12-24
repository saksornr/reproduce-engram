"""Collect the numbers the blog charts need from results/ into docs/data.js."""
import csv, json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
runs = {r["run"]: r for r in csv.DictReader(open(R / "results/runs.csv"))}
book = {r["run"]: r for r in json.load(open(R / "results/closed_book_breakdown.json"))}
pairs = {(p["a"], p["b"]): p for p in json.load(open(R / "results/paired_differences.json"))}


def run(key, label, group, note=""):
    r = runs[key]
    return dict(label=label, group=group, note=note, score=float(r["mean_criteria_pct"]), full=int(r["all_pass"]),
                n=int(r["n_scored"]), tokens=int(r["tokens_per_query"]))


OLD = "Older shell tools"
data = {
    "runs": [
        run("qwen4-35b-a3b", "Untrained 35B", "base", OLD),
        run("citation-append-historical", "Two searches + citation repair", "search"),
        run("list-frozen-historical", "Two searches", "search"),
        run("list-trained-historical", "Two searches, trained picker", "search"),
        run("proactive-cards", "Wider reading + source cards", "search"),
        run("study-notes-selected", "Averaged reader + notes", "search"),
        run("list-draft-historical", "One search", "search"),
        run("qwen35-indexed-control", "Untrained 4B", "base"),
        run("study-notes-control-base-qwen35", "Untrained 4B + notes", "base"),
        run("study-med-indexed-control", "Study-Med", "study"),
        run("grpo-study-med-research", "Study-Med + GRPO v2", "study"),
        run("study-notes-grpo-step-8", "Study-Med + notes + GRPO", "study"),
        run("study-notes-control-study-med", "Study-Med + notes", "study"),
        run("grpo-study-med", "Study-Med + GRPO v1", "study"),
        run("grpo-study-replay", "Replay study + GRPO", "study", OLD),
        run("proactive-control", "Study-Med + its own wiki", "study"),
        run("grpo-study-high", "Study-High + GRPO", "study", OLD),
    ],
    "book": [dict(label=l, yes=book[k]["pos_full"]["said_yes"], no=book[k]["neg_full"]["said_yes"]) for k, l in [
        ("grpo-study-med", "Study-Med + GRPO v1"), ("grpo-study-med-research", "Study-Med + GRPO v2"),
        ("proactive-study", "Study-Med + evidence reader"), ("grpo-study-high", "Study-High + GRPO"),
        ("grpo-study-replay", "Replay study + GRPO"), ("study-notes-selected", "Averaged reader"),
        ("list-correction", "Trained picker")]],
    "pairs": [dict(label=l, **{k: pairs[(a, b)][k] for k in ("diff", "lo", "hi", "n_tasks")}) for a, b, l in [
        ("study-med-indexed-control", "qwen35-indexed-control", "Study"),
        ("study-notes-control-base-qwen35", "qwen35-indexed-control", "Notes, untrained 4B"),
        ("study-notes-control-study-med", "study-med-indexed-control", "Notes, Study-Med"),
        ("grpo-study-med", "study-med-indexed-control", "GRPO v1"),
        ("grpo-study-med-research", "study-med-indexed-control", "GRPO v2"),
        ("study-notes-grpo-step-8", "study-notes-control-study-med", "GRPO on top of notes"),
        ("list-frozen-historical", "list-draft-historical", "Second search, 80 tasks"),
        ("list-frozen-fresh", "list-draft-fresh", "Second search, 45 tasks"),
        ("citation-append-historical", "list-frozen-historical", "Citation repair, 80 tasks"),
        ("citation-append-fresh", "list-frozen-fresh", "Citation repair, 45 tasks")]],
}
(R / "docs/data.js").write_text("window.BLOG = " + json.dumps(data, indent=1) + ";\n")
