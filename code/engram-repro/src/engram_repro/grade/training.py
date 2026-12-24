"""Full task-rubric feedback for GRPO with a local judge."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from engram_repro.env.agent import canonical_answer
from engram_repro.grade.judge import judge_criterion


@lru_cache(maxsize=1)
def _client(url):
    from openai import OpenAI
    return OpenAI(base_url=url, api_key="EMPTY", timeout=600)


def grade_group(url, tasks, answers):
    client = _client(url)
    jobs = {}
    for task, answer in zip(tasks, answers, strict=True):
        if answer.strip():
            key = (task["id"], answer)
            jobs[key] = (task, canonical_answer(answer))
    items = [(key, task, criterion, answer) for key, (task, answer) in jobs.items()
             for criterion in task["criteria"]]

    def evaluate(item):
        key, task, criterion, answer = item
        verdict, why = judge_criterion(client, task, criterion, answer)
        if why.startswith("unparseable judge output:"):
            raise ValueError(f"Judge returned an invalid verdict for {task['id']}/{criterion['id']}")
        return key, criterion["id"], verdict

    results = {key: {} for key in jobs}
    with ThreadPoolExecutor(max_workers=36) as pool:
        for key, ident, verdict in pool.map(evaluate, items):
            results[key][ident] = verdict
    scores = []
    for task, answer in zip(tasks, answers, strict=True):
        verdicts = results.get((task["id"], answer), {})
        mean = sum(verdicts.values()) / len(verdicts) if verdicts else 0
        complete = bool(verdicts) and all(verdicts.values())
        reward = mean + 0.3 * complete if answer.strip() else -1.0
        scores.append((reward, {"judge": verdicts, "rubric_coverage": mean, "complete_evidence": complete}))
    return scores
