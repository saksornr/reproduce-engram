"""Draw the four blog charts from results/. Needs matplotlib."""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1]
(R / "figures").mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID, GRAY = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4", "#a3a3a3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "figure.dpi": 100})
runs = {r["run"]: r for r in csv.DictReader(open(R / "results/runs.csv"))}
score = lambda n: float(runs[n]["mean_criteria_pct"])


def frame(w, h, title, sub, left, bottom=0.11, top=None):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=left, right=0.95, bottom=bottom, top=top or 1 - 1.05 / h)
    fig.text(0.025, 1 - 0.33 / h, title, fontsize=14, weight="bold")
    fig.text(0.025, 1 - 0.63 / h, sub, fontsize=10, color=MUTED)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0); ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(R / "figures" / name, dpi=200, facecolor="white"); plt.close(fig)


# 1. closed book
book = {r["run"]: r for r in json.load(open(R / "results/closed_book_breakdown.json"))}
order = [("grpo-study-med", "Study-Med + GRPO v1"), ("grpo-study-med-research", "Study-Med + GRPO v2"),
         ("proactive-study", "Study-Med + evidence reader"), ("grpo-study-high", "Study-High + GRPO"),
         ("grpo-study-replay", "Replay study + GRPO"), ("study-notes-selected", "Averaged reader"),
         ("list-correction", "List-correction adapter")]
fig, ax = frame(9, 5.2, "The models say “yes” about as often when the answer is no",
                "Share of closed-book questions answered “yes”, full-question probes only (463 true, 1,709 false)", 0.29)
for i, (k, lab) in enumerate(order):
    t, f = book[k]["pos_full"]["said_yes"], book[k]["neg_full"]["said_yes"]
    ax.plot([t, f], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter(f, i, s=95, color=ORANGE, edgecolor="white", lw=2, zorder=2, label="Matter does not qualify" if not i else None)
    ax.scatter(t, i, s=95, color=BLUE, edgecolor="white", lw=2, zorder=3, label="Matter qualifies" if not i else None)
ax.set_yticks(range(len(order)), [o[1] for o in order]); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)]); ax.grid(axis="x", color=GRID, lw=1)
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], frameon=False, loc="upper right"); save(fig, "closed_book.png")

# 2. score vs tokens
pts = [("qwen4-35b-a3b", "Untrained 35B", GRAY, (9, -4)), ("qwen35-indexed-control", "Untrained 4B", GRAY, (-4, 10)),
       ("study-notes-control-base-qwen35", "Untrained 4B + notes", GRAY, (9, -4)),
       ("study-med-indexed-control", "Study-Med", BLUE, (9, -4)), ("study-notes-control-study-med", "Study-Med + notes", BLUE, (9, -1)),
       ("grpo-study-med", "Study-Med + GRPO v1", BLUE, (9, -9)), ("study-notes-selected", "Averaged reader + notes", BLUE, (-90, 11)),
       ("list-draft-historical", "One search", BLUE, (-22, -19)), ("list-frozen-historical", "Two searches", BLUE, (-88, -4)),
       ("citation-append-historical", "Two searches +\ncitation repair", BLUE, (9, -8))]
fig, ax = frame(9, 5.6, "Study made the model cheaper. More searching made it better.",
                "Mean rubric criteria passed vs. tokens per query, 80 evaluation tasks", 0.09)
for n, lab, c, off in pts:
    x, y = float(runs[n]["tokens_per_query"]) / 1000, score(n)
    ax.scatter(x, y, s=95, color=c, edgecolor="white", lw=2, zorder=3)
    ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=9.5)
ax.set_xlim(0, 92); ax.set_ylim(10, 70); ax.set_yticks(range(10, 71, 10), [f"{v}%" for v in range(10, 71, 10)])
ax.set_xticks(range(0, 91, 15), [f"{v}k" if v else "0" for v in range(0, 91, 15)]); ax.set_xlabel("Tokens per query"); ax.grid(axis="y", color=GRID, lw=1)
for c, lab in ((GRAY, "Untrained"), (BLUE, "Built on study weights")):
    ax.scatter([], [], s=95, color=c, label=lab)
ax.legend(frameon=False, loc="upper left"); save(fig, "score_vs_tokens.png")

# 3. ladder
bars = [("grpo-study-high", "Study-High + GRPO*"), ("proactive-control", "Study-Med + its own wiki"), ("grpo-study-replay", "Replay study + GRPO*"),
        ("grpo-study-med", "Study-Med + GRPO v1"), ("study-notes-control-study-med", "Study-Med + notes"), ("study-notes-grpo-step-8", "Study-Med + notes + GRPO"),
        ("grpo-study-med-research", "Study-Med + GRPO v2"), ("study-med-indexed-control", "Study-Med"),
        ("study-notes-selected", "Averaged reader + notes"), ("proactive-cards", "Wider reading + source cards"),
        ("list-trained-historical", "Two searches, trained policy"), ("list-frozen-historical", "Two searches, frozen policy"),
        ("citation-append-historical", "Two searches + citation repair")]
fig, ax = frame(9, 6.6, "Study and GRPO alone landed below the untrained 4B",
                "Mean rubric criteria passed, 80 evaluation tasks, same 35B judge", 0.31, bottom=0.13)
for i, (n, lab) in enumerate(bars):
    ax.barh(i, score(n), height=0.6, color=BLUE, zorder=2)
    ax.text(score(n) + 0.7, i, f"{score(n):.1f}%", va="center", fontsize=9.5, zorder=4, bbox=dict(fc="white", ec="none", pad=1))
for n, lab in (("qwen35-indexed-control", "Untrained 4B"), ("qwen4-35b-a3b", "Untrained 35B")):
    ax.axvline(score(n), color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=3)
    ax.text(score(n) + 0.7, -0.85, f"{lab} {score(n):.1f}%", fontsize=9.5, color=MUTED, va="center")
ax.set_yticks(range(len(bars)), [b[1] for b in bars]); ax.set_ylim(len(bars) - 0.4, -1.3); ax.set_xlim(0, 78)
ax.set_xticks(range(0, 71, 10), [f"{v}%" for v in range(0, 71, 10)]); ax.grid(axis="x", color=GRID, lw=1)
fig.text(0.025, 0.03, "* Older shell-style tools; the untrained 4B scored 24.6% with those (four missing runs counted as zero).", fontsize=9, color=MUTED)
save(fig, "all_runs.png")

# 4. paired differences
P = {(r["a"], r["b"]): r for r in json.load(open(R / "results/paired_differences.json"))}
sel = [("study-med-indexed-control", "qwen35-indexed-control", "Study (vs. untrained 4B)"),
       ("study-notes-control-base-qwen35", "qwen35-indexed-control", "Notes, untrained 4B"),
       ("study-notes-control-study-med", "study-med-indexed-control", "Notes, Study-Med"),
       ("grpo-study-med", "study-med-indexed-control", "GRPO v1"), ("grpo-study-med-research", "study-med-indexed-control", "GRPO v2"),
       ("study-notes-grpo-step-8", "study-notes-control-study-med", "GRPO on top of notes"),
       ("list-frozen-historical", "list-draft-historical", "Second search, 80 tasks"), ("list-frozen-fresh", "list-draft-fresh", "Second search, 45 tasks"),
       ("citation-append-historical", "list-frozen-historical", "Citation repair, 80 tasks"), ("citation-append-fresh", "list-frozen-fresh", "Citation repair, 45 tasks")]
fig, ax = frame(9, 5.8, "What each change did to the score",
                "Change in mean criteria passed, percentage points, with 95% intervals (resampled by task family)", 0.28)
ax.axvline(0, color=GRAY, lw=1.5, zorder=1)
for i, (a, b, lab) in enumerate(sel):
    r = P[(a, b)]
    ax.plot([r["lo"], r["hi"]], [i, i], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(r["diff"], i, s=80, color=BLUE, edgecolor="white", lw=2, zorder=3)
    ax.text(18.5, i, f"{r['diff']:+.1f}", va="center", ha="right", fontsize=9.5)
ax.set_yticks(range(len(sel)), [s[2] for s in sel]); ax.invert_yaxis(); ax.set_xlim(-15, 19)
ax.set_xticks(range(-15, 16, 5), [f"{v:+d}" if v else "0" for v in range(-15, 16, 5)]); ax.grid(axis="x", color=GRID, lw=1)
save(fig, "paired_differences.png")
