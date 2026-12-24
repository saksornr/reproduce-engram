"""Rule-based grader for Harvey C&H firm-knowledge rubrics (used as the RL reward).

Answer format every agent is asked to produce (stated in the system prompt):

    ## Qualifying matters
    - 1003-00001 — <one-line reason> — <supporting file paths>
    - ...
    <free-form reasoning>

Rules (anti-gaming, see plan §4):
  * asserted set   = matter ids inside the `## Qualifying matters` section only.
  * kind "matter"  : criterion says "Identifies matter X ... as ..." (or title "Qualifying matter — ... X")
                     -> pass iff X in asserted set; if it also cites file(s) ("citing f.docx"),
                        one cited stem must appear on a line containing X.
  * kind "doc"     : document/record criterion naming one matter id and explicit file names
                     -> pass iff any listed file stem appears on a line that also contains that id.
  * kind "precision": "Does not assert any qualifying matter outside: A; B; ..."
                     -> pass iff asserted set ⊆ allow-list.
  * anything else  -> None (left to the LLM judge, not used in the reward).

Reward = 1[precision passed or absent] * mean(non-precision rule-gradable passes) - lam * total_tokens / 100k,
and 0 when the asserted set is more than twice the allow-list size (id dumps).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

MATTER_RE = re.compile(r"\b\d{4}-\d{5}\b")
FILE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.&()'-]*\.(?:docx|eml|xlsx|pptx|md)\b", re.I)
SECTION_RE = re.compile(r"^\s*#{1,6}\s*qualifying matters\b.*$", re.I | re.M)
HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S", re.M)
PRECISION_RE = re.compile(r"^\s*Does not assert any qualifying matter outside:", re.I)
IDENTIFIES_RE = re.compile(r"^\s*(?:For matter \S+[^,]*,\s*)?Identifies matter (\d{4}-\d{5})\b", re.I)
DOC_TITLE_RE = re.compile(
    r"^(proof document|executed (?:document|agreement)|delivery evidence|proof\b|[^—]*\brecords?\b)", re.I
)
CLASSIFY_HINT_RE = re.compile(r"\b(bucket|places matter|count|average|reports )", re.I)


@dataclass
class Rule:
    kind: str  # matter | doc | precision
    matter: str | None = None
    files: tuple[str, ...] = ()
    allow: frozenset[str] = frozenset()


def stem(name: str) -> str:
    n = name.strip().lower()
    return re.sub(r"\.(docx|eml|xlsx|pptx|md)$", "", n)


def classify(criterion: dict) -> Rule | None:
    """Map one rubric criterion to a rule, or None when only an LLM judge can grade it."""
    title = criterion.get("title", "")
    mc = criterion.get("match_criteria", "")
    if PRECISION_RE.match(mc):
        return Rule("precision", allow=frozenset(MATTER_RE.findall(mc)))
    ids = list(dict.fromkeys(MATTER_RE.findall(mc)))
    files = tuple(dict.fromkeys(stem(f) for f in FILE_RE.findall(mc)))
    m = IDENTIFIES_RE.match(mc)
    if m and len(ids) == 1 and re.search(r"\bas (?:a |an )?(?:qualifying|holding a qualifying)", mc, re.I):
        cite = files if re.search(r"\bciting\b", mc, re.I) else ()
        return Rule("matter", matter=m.group(1), files=cite)
    if title.lower().startswith("qualifying matter") and len(ids) == 1 and not CLASSIFY_HINT_RE.search(mc):
        return Rule("matter", matter=ids[0])
    if DOC_TITLE_RE.match(title) and len(ids) == 1 and files:
        return Rule("doc", matter=ids[0], files=files)
    return None


def asserted_ids(answer: str) -> set[str]:
    m = SECTION_RE.search(answer)
    if not m:
        return set()
    rest = answer[m.end():]
    nxt = HEADING_RE.search(rest)
    section = rest[: nxt.start()] if nxt else rest
    return set(MATTER_RE.findall(section))


def _lines_with(answer: str, matter: str) -> list[str]:
    return [ln.lower() for ln in answer.splitlines() if matter in ln]


def _stem_on_line(stems: tuple[str, ...], lines: list[str]) -> bool:
    return any(s in ln for s in stems for ln in lines)


def grade_rule(rule: Rule, answer: str, asserted: set[str]) -> bool:
    if rule.kind == "precision":
        return asserted <= rule.allow
    if rule.kind == "matter":
        if rule.matter not in asserted:
            return False
        return not rule.files or _stem_on_line(rule.files, _lines_with(answer, rule.matter))
    if rule.kind == "doc":
        return _stem_on_line(rule.files, _lines_with(answer, rule.matter))
    raise ValueError(rule.kind)


def grade(task: dict, answer: str) -> dict:
    """Return per-criterion verdicts (True/False/None) plus summary fields."""
    asserted = asserted_ids(answer)
    verdicts: dict[str, bool | None] = {}
    kinds: dict[str, str | None] = {}
    allow_sizes = []
    n_matter_rules = 0
    for c in task["criteria"]:
        r = classify(c)
        kinds[c["id"]] = r.kind if r else None
        if r is None:
            verdicts[c["id"]] = None
            continue
        if r.kind == "precision":
            allow_sizes.append(len(r.allow))
        if r.kind == "matter":
            n_matter_rules += 1
        verdicts[c["id"]] = grade_rule(r, answer, asserted)
    gradable = [v for v in verdicts.values() if v is not None]
    precision = [verdicts[k] for k, kd in kinds.items() if kd == "precision"]
    # Reward signal excludes precision criteria: they only gate (an empty answer must not earn credit).
    positive = [v for k, v in verdicts.items() if v is not None and kinds[k] != "precision"]
    limit = 2 * (max(allow_sizes) if allow_sizes else max(n_matter_rules, 3))
    return {
        "verdicts": verdicts,
        "kinds": kinds,
        "asserted": sorted(asserted),
        "n_gradable": len(gradable),
        "mean_pass": sum(gradable) / len(gradable) if gradable else None,
        "mean_positive": sum(positive) / len(positive) if positive else None,
        "precision_ok": all(precision) if precision else True,
        "dump": len(asserted) > limit,
    }


def reward(task: dict, answer: str, total_tokens: int, lam: float = 0.1, *, format_bonus: float = 0.0) -> float:
    g = grade(task, answer)
    if g["dump"] or not g["precision_ok"] or g["mean_positive"] is None:
        base = 0.0
    else:
        base = g["mean_positive"] + format_bonus
    return base - lam * total_tokens / 100_000


def load_tasks(tasks_dir: Path) -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(tasks_dir.glob("*/task.json"))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, default=Path("~/data/harvey-labs/tasks/firm-knowledge/tasks"))
    ap.add_argument("--splits", type=Path, default=Path("splits"))
    ap.add_argument("--coverage", action="store_true")
    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks.expanduser())
    if a.coverage:
        groups = {"all": list(tasks)}
        for s in ("train", "eval"):
            p = a.splits / f"{s}.txt"
            if p.exists():
                groups[s] = p.read_text().split()
        for name, ids in groups.items():
            n = g = 0
            kinds: dict[str, int] = {}
            no_rule_tasks = 0
            for t in ids:
                ks = [classify(c) for c in tasks[t]["criteria"]]
                n += len(ks)
                g += sum(k is not None for k in ks)
                no_rule_tasks += all(k is None or k.kind == "precision" for k in ks)
                for k in ks:
                    kinds[k.kind if k else "judge"] = kinds.get(k.kind if k else "judge", 0) + 1
            print(json.dumps({"split": name, "tasks": len(ids), "criteria": n, "rule_gradable": g,
                              "share": round(g / n, 3), "kinds": kinds,
                              "tasks_without_reward_rules": no_rule_tasks}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
