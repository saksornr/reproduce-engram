"""Use the evaluated policy to verify retrieved matters before writing the answer."""

from concurrent.futures import Executor
import re
import time

from engram_repro.env.agent import Transcript, canonical_answer
from engram_repro.env.prompts import FINAL_FORMAT


POSITIVE = re.compile(r"^YES\s*\|\s*(\d+)\s*\|\s*(.+)", re.I)
REVIEW = """Assess one potential matter using its document excerpts. Include it only if the documents support all conditions of the request and show this firm's relevant work for this matter. A reference to a hypothetical, a draft when execution is required, or another matter is insufficient. For comparison or count requests, identify whether this matter belongs in the requested group.

Reply NO if any decisive condition lacks support. Otherwise reply on one line in this format:
YES | <number of strongest supporting document> | <specific factual reason grounded in that excerpt>
"""
SYNTHESIZE = """Answer the original request from the verified findings supplied below. Address counts, comparisons, and requests for documents explicitly. State any limit of the checked evidence. Preserve the citations. Only include qualifying matters from the verified findings.

Use the two headings `## Qualifying matters` and `## Answer`. Under the first list each qualifying matter with a specific reason and a source path. Under the second answer the request.
"""


def assess(client, model, messages, max_tokens, extra_body):
    reply = client.chat.completions.create(model=model, messages=messages, temperature=0.0, max_tokens=max_tokens,
                                           extra_body=extra_body)
    response = reply.choices[0].message.content or ""
    usage = {"prompt_tokens": reply.usage.prompt_tokens, "completion_tokens": reply.usage.completion_tokens}
    return response.strip(), usage


def review_episode(client, model, task, index, worker: Executor, extra_body: dict) -> Transcript:
    started = time.monotonic()
    request = task["instructions"].split("\n\nOutput:")[0].strip()
    docs = {}
    for hit in index.hits(task["title"], limit=16) + index.hits(request, limit=12):
        current = docs.setdefault(hit.matter, [])
        if hit.path not in {doc.path for doc in current} and len(current) < 2:
            current.append(hit)

    def verify(item):
        matter, evidence = item
        excerpts = "\n\n".join(f"{i}. {doc.render()}" for i, doc in enumerate(evidence, 1))
        content = f"Request\n{request}\n\nMatter {matter}\n{excerpts}"
        messages = [{"role": "system", "content": REVIEW}, {"role": "user", "content": content}]
        answer, usage = assess(client, model, messages, 130, extra_body)
        match = POSITIVE.match(answer)
        finding = None
        if match and 1 <= int(match[1]) <= len(evidence):
            finding = matter, match[2], evidence[int(match[1]) - 1].path
        return finding, {"matter": matter, "evidence": excerpts, "response": answer, "usage": usage}

    reviews = list(worker.map(verify, docs.items()))
    accepted = [finding for finding, _ in reviews if finding]
    evidence = "\n".join(f"- {matter} — {why} — {path}" for matter, why, path in accepted)
    if not evidence:
        evidence = "No matter met the verification standard in the search excerpts."
    messages = [{"role": "system", "content": SYNTHESIZE},
                {"role": "user", "content": f"Original request\n{request}\n\nVerified findings\n{evidence}"}]
    answer, usage = assess(client, model, messages, 1700, extra_body)
    messages.append({"role": "assistant", "content": answer})
    transcript = Transcript(task_id=task["id"], model=model, messages=messages, usage=[usage],
                            answer=canonical_answer(answer), finish_reason="answer",
                            seconds=round(time.monotonic() - started, 1), native_format=FINAL_FORMAT.search(answer) is not None)
    transcript.review = [trace for _, trace in reviews]
    return transcript
