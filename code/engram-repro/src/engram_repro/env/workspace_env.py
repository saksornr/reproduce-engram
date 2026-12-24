"""TRL `environment_factory` environment for C&H agent RL.

TRL (1.19.0, GRPOTrainer) contract, read from trl/trainer/grpo_trainer.py:
  * one instance per rollout, reused across batches; `reset(**dataset_row)` is called before each
    rollout and its string return value is appended to the last user message;
  * every public method other than reset/get_reward becomes a tool (schema from type hints + docstring);
  * reward functions receive `environments=[...]` plus the dataset columns, so the final answer
    (the last assistant message, which is not a tool call) is graded in `law_reward` below.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from engram_repro.env.evidence import EvidenceIndex
from engram_repro.env.prompts import FINAL_FORMAT
from engram_repro.env.tools import MAX_CHARS, TIMEOUT_S, Workspace
from engram_repro.grade.rules import MATTER_RE, classify, grade, reward as rule_reward

WORKSPACE = os.environ.get("CH_WORKSPACE", str(Path("~/data/workspace").expanduser()))
TASKS_DIR = os.environ.get("CH_TASKS", str(Path("~/data/harvey-labs/tasks/firm-knowledge/tasks").expanduser()))
LAMBDA = float(os.environ.get("CH_LAMBDA", "0.1"))
# Tool-call budget per rollout (= max_tool_calling_iterations). TRL ends a rollout that runs out of
# iterations without a final answer (reward 0), so the env warns the model when 2 calls remain.
MAX_CALLS = int(os.environ.get("CH_MAX_TOOL_CALLS", "16"))
TOOL_CHARS = int(os.environ.get("CH_TRAIN_TOOL_CHARS", str(MAX_CHARS)))
TOOL_TIMEOUT = int(os.environ.get("CH_TRAIN_TOOL_TIMEOUT", str(TIMEOUT_S)))
FORMAT_BONUS = float(os.environ.get("CH_FORMAT_BONUS", "0"))
ROLLOUT_LOG = os.environ.get("CH_TRAIN_ROLLOUT_LOG")
INDEX_PATH = os.environ.get("CH_EVIDENCE_DB")
RESEARCH_REWARD = os.environ.get("CH_RESEARCH_REWARD") == "1"
FORMAT_RE = FINAL_FORMAT
BUDGET_NOTE = ("\n[Tool budget: {left} call(s) left. Stop searching soon and write your final answer "
               "(## Qualifying matters, then ## Answer) without calling a tool.]")

_TASK_CACHE: dict[str, dict] = {}


def get_task(task_id: str) -> dict:
    if task_id not in _TASK_CACHE:
        _TASK_CACHE[task_id] = json.loads((Path(TASKS_DIR) / task_id / "task.json").read_text())
    return _TASK_CACHE[task_id]


class LawFirmEnv:
    def __init__(self, workspace: str | None = None):
        self._ws = Workspace(workspace or WORKSPACE, max_chars=TOOL_CHARS, timeout_s=TOOL_TIMEOUT)
        self._task_id: str | None = None
        self._n_calls = 0
        self._n_errors = 0
        self._tool_time = 0.0

    def reset(self, task_id: str | None = None, **_: object) -> None:
        self._task_id = task_id
        self._n_calls = 0
        self._n_errors = 0
        self._tool_time = 0.0
        return None

    def bash(self, command: str) -> str:
        """Run a read-only shell command in /workspace (rg, grep, find, ls, cat, head, wc, jq, awk, sort, uniq, comm). Output is truncated at about 4000 tokens.

        Args:
            command: The shell command to run.

        Returns:
            The command output.
        """
        self._n_calls += 1
        start = time.monotonic()
        out = self._ws.bash(command)
        self._tool_time += time.monotonic() - start
        self._n_errors += out.startswith("error:")
        return out + self._budget_note()

    def read(self, path: str, offset: int = 1, limit: int = 400) -> str:
        """Read a workspace file with line numbers.

        Args:
            path: File path, absolute under /workspace or relative to it.
            offset: First line to show (1-based).
            limit: Number of lines to show.

        Returns:
            The numbered file lines.
        """
        self._n_calls += 1
        start = time.monotonic()
        out = self._ws.read(path, offset, limit)
        self._tool_time += time.monotonic() - start
        self._n_errors += out.startswith("error:")
        return out + self._budget_note()

    def _budget_note(self) -> str:
        left = MAX_CALLS - self._n_calls
        return BUDGET_NOTE.format(left=max(left, 0)) if left <= 2 else ""


class IndexedLawFirmEnv(LawFirmEnv):
    def __init__(self):
        super().__init__()
        self._index = EvidenceIndex(INDEX_PATH)
        self._seen_queries: set[tuple[str, int, str]] = set()
        self._retrieved_matters: set[str] = set()

    def reset(self, task_id: str | None = None, **kwargs: object) -> None:
        super().reset(task_id, **kwargs)
        self._seen_queries.clear()
        self._retrieved_matters.clear()

    def search(self, query: str, limit: int = 8, matter_id: str = "") -> str:
        """Rank raw documents by query and return document paths and excerpts.

        Args:
            query: Short query with characteristic terms or a client name.
            limit: Maximum number of documents.
            matter_id: Optional exact matter identifier for a focused lookup.

        Returns:
            Matching document excerpts and paths.
        """
        self._n_calls += 1
        key = (query, limit, matter_id)
        if key in self._seen_queries:
            return "These exact arguments were already used. Check that result or try narrower terms." + self._budget_note()
        self._seen_queries.add(key)
        start = time.monotonic()
        hits = self._index.hits(query, limit=limit, matter_id=matter_id)
        self._retrieved_matters.update(hit.matter for hit in hits[:4])
        out = "\n\n".join(hit.render() for hit in hits) or "No documents matched the query."
        self._tool_time += time.monotonic() - start
        return out + self._budget_note()

    def read(self, path: str, offset: int = 1, limit: int = 400) -> str:
        """Read a workspace file with line numbers.

        Args:
            path: File path, absolute under /workspace or relative to it.
            offset: First line to show (1-based).
            limit: Number of lines to show.

        Returns:
            The numbered file lines.
        """
        result = super().read(path, offset, limit)
        matter = MATTER_RE.search(path)
        if matter and not result.startswith("error:"):
            self._retrieved_matters.add(matter.group())
        return result


class IndexedReadEnv(IndexedLawFirmEnv):
    # TRL exposes public callable methods as tools.
    bash = None


def final_answer(completion: list[dict] | str) -> str:
    """Last assistant message without tool calls (TRL conversational completion = list of messages)."""
    if isinstance(completion, str):
        return completion
    for msg in reversed(completion):
        if msg.get("role") == "assistant" and not msg.get("tool_calls"):
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            return content
    return ""


def evidence_reward(task: dict, answer: str, num_tokens: int, *, return_details: bool = False):
    """Reward structure independently, with partial credit for correct evidence and a false-positive cost."""
    formatted = FINAL_FORMAT.search(answer) is not None
    result = grade(task, answer)
    asserted = set(result["asserted"])
    rules = [classify(criterion) for criterion in task["criteria"]]
    allowed_sets = [r.allow for r in rules if r and r.kind == "precision"]
    allowed = set.intersection(*(set(values) for values in allowed_sets)) if allowed_sets else None
    false_positive_rate = len(asserted - allowed) / len(asserted) if allowed is not None and asserted else 0.0
    coverage = result["mean_positive"] or 0.0
    accuracy = coverage * (1 - false_positive_rate) ** 2
    if result["dump"]:
        accuracy = 0.0
    completion = 0.10 if formatted else (0.0 if answer.strip() else -0.16)
    complete_evidence = 0.18 if formatted and result["precision_ok"] and coverage == 1.0 else 0.0
    score = accuracy + completion + complete_evidence - 0.20 * false_positive_rate - 0.10 * result["dump"]
    score -= LAMBDA * num_tokens / 100_000
    if return_details:
        return score, {"rubric_coverage": coverage, "false_positive_rate": false_positive_rate,
                       "complete_evidence": bool(complete_evidence), "dump": result["dump"]}
    return score


def search_reward(task: dict, retrieved: set[str]) -> tuple[float, dict]:
    rules = map(classify, task["criteria"])
    expected = {r.matter for r in rules if r and r.matter}
    found = expected & retrieved
    recall = len(found) / len(expected) if expected else 0.0
    precision = len(found) / len(retrieved) if retrieved else 0.0
    reward = 0.28 * recall + 0.08 * precision if retrieved else -0.12
    return reward, {"retrieval_recall": recall, "retrieval_precision": precision, "retrieval_reward": reward}


def law_reward(prompts, completions, completion_ids=None, task_id=None, environments=None, **_):
    """GRPO reward: gated rule pass rate minus LAMBDA * total tokens / 100k (plan §4)."""
    out = []
    records = []
    judge_url = os.environ.get("CH_CRITERION_JUDGE_URL")
    if judge_url:
        from engram_repro.grade.training import grade_group
        scored = grade_group(judge_url, [get_task(tid) for tid in task_id],
                             [final_answer(item) for item in completions])
    for i, comp in enumerate(completions):
        n_comp = len(completion_ids[i]) if completion_ids is not None else 0
        answer = final_answer(comp)
        formatted = FORMAT_RE.search(answer) is not None
        task = get_task(task_id[i])
        env = environments[i] if environments else None
        if judge_url:
            score, details = scored[i]
        elif INDEX_PATH:
            score, details = evidence_reward(task, answer, n_comp, return_details=True)
            if RESEARCH_REWARD:
                retrieved = env._retrieved_matters if env else set()
                bonus, search_details = search_reward(task, retrieved)
                score = 1.5 * score - 0.12 * formatted + bonus
                details.update(search_details)
        else:
            score = rule_reward(task, answer, n_comp, LAMBDA, format_bonus=FORMAT_BONUS * formatted)
            details = {}
        out.append(score)
        if ROLLOUT_LOG:
            records.append({"task_id": task_id[i], "completion": comp, "answer": answer,
                            "tokens": n_comp, "tool_calls": env._n_calls if env else None,
                            "tool_errors": env._n_errors if env else None,
                            "tool_seconds": round(env._tool_time, 3) if env else None,
                            "formatted": formatted, "reward": score, **details})
    if records:
        path = Path(ROLLOUT_LOG)
        rank = os.environ.get("RANK", "0")
        path = path.with_name(f"{path.stem}.{rank}{path.suffix}")
        with path.open("a", encoding="utf-8") as log:
            log.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    return out
