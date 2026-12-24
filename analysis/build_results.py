"""Turn the raw judged transcripts into the small CSV/JSON files the blog uses.

    python analysis/build_results.py /path/to/machine-study
"""
import csv, json, random, re, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "engram-repro/src"))


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


files = sorted((ROOT / "artifacts/ch-runs/final/judged").glob("*.jsonl")) + sorted(ROOT.glob("runs/*/judged/*.jsonl"))
scores, table, tokens = {}, [], {}
for f in files:
    name = f.name.replace(".eval.judged.jsonl", "")
    rows = load(f)
    if name == "study-med-ranking-audit" or name.startswith("evidence-diagnostic"):
        continue  # several rows per task: training rollouts and the reading diagnostic
    scores[name] = {r["task_id"]: (sum(map(bool, r["judge"].values())) / len(r["judge"]), all(r["judge"].values()))
                    for r in rows}
    assert len(scores[name]) == len(rows), name
    tok = [r["trajectory_tokens"] for r in rows if r.get("trajectory_tokens")]
    if len(tok) == len(rows):
        tokens[name] = round(sum(tok) / len(tok))
    for tid, (m, a) in sorted(scores[name].items()):
        table.append([name, tid, round(m, 6), int(a)])
with open(OUT / "per_task_scores.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["run", "task_id", "criteria_pass", "all_pass"]); w.writerows(table)
with open(OUT / "runs.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["run", "n_scored", "mean_criteria_pct", "all_pass", "tokens_per_query"])
    for n, s in scores.items():
        w.writerow([n, len(s), round(100 * sum(m for m, _ in s.values()) / len(s), 2), sum(a for _, a in s.values()), tokens.get(n, "")])

from engram_repro.grade.rules import load_tasks
from engram_repro.tasks import split as S
fam = {tid: i for i, comp in enumerate(S.components(load_tasks(ROOT / "data/tasks"))) for tid in comp}


def paired(a, b, n=10000, seed=0):
    ids = sorted(set(scores[a]) & set(scores[b]))
    d = {i: 100 * (scores[a][i][0] - scores[b][i][0]) for i in ids}
    groups = {}
    for i in ids:
        groups.setdefault(fam[i], []).append(d[i])
    g, rng, reps = list(groups.values()), random.Random(seed), []
    for _ in range(n):
        s = [x for _ in g for x in rng.choice(g)]
        reps.append(sum(s) / len(s))
    reps.sort()
    return dict(a=a, b=b, n_tasks=len(ids), families=len(g), diff=round(sum(d.values()) / len(d), 2),
                lo=round(reps[int(.025 * n)], 2), hi=round(reps[int(.975 * n)], 2))


PAIRS = [("study-med-indexed-control", "qwen35-indexed-control"),
         ("study-notes-control-base-qwen35", "qwen35-indexed-control"),
         ("study-notes-control-study-med", "study-med-indexed-control"),
         ("study-notes-control-study-med", "study-notes-control-base-qwen35"),
         ("grpo-study-med", "study-med-indexed-control"),
         ("grpo-study-med-research", "study-med-indexed-control"),
         ("study-notes-grpo-step-8", "study-notes-control-study-med"),
         ("proactive-control", "proactive-raw"), ("proactive-trained", "proactive-control"),
         ("list-frozen-historical", "list-draft-historical"), ("list-trained-historical", "list-frozen-historical"),
         ("list-frozen-fresh", "list-draft-fresh"), ("list-trained-fresh", "list-frozen-fresh"),
         ("citation-append-historical", "list-frozen-historical"), ("citation-append-fresh", "list-frozen-fresh"),
         ("citation-append-historical", "qwen35-indexed-control"), ("citation-append-historical", "qwen4-35b-a3b")]
res = [paired(*p) for p in PAIRS]
(OUT / "paired_differences.json").write_text(json.dumps(res, indent=1))
for r in res:
    print(r)

# Same rule for every run: the first yes/no word in the response.
def word(r):
    m = re.search(r"\b(yes|no)\b", (r["response"] or "").lower())
    return m.group(1) if m else None


yes = lambda r: word(r) == "yes"
no = lambda r: word(r) == "no"
book = []
for f in sorted(ROOT.glob("runs/*/*.probes.jsonl")) + sorted(ROOT.glob("runs/*/closed-book.jsonl")):
    rows = [r for r in load(f) if r["type"] == "yesno"]
    row = {"run": f.parent.name}
    for key, sel in [("pos_all", lambda r: r["label"] == "yes"), ("pos_full", lambda r: r["label"] == "yes" and r["kind"] == "full"),
                     ("pos_sub", lambda r: r["label"] == "yes" and r["kind"] == "sub"), ("neg_full", lambda r: r["label"] == "no")]:
        x = [r for r in rows if sel(r)]
        row[key] = {"n": len(x), "said_yes": round(100 * sum(map(yes, x)) / len(x), 1), "said_no": round(100 * sum(map(no, x)) / len(x), 1)}
    book.append(row); print(row)
(OUT / "closed_book_breakdown.json").write_text(json.dumps(book, indent=1))
