"""Evaluation agent loop against any OpenAI-compatible chat endpoint (vLLM server).

run_episode(client, model, task, workspace) -> Transcript (dict), with per-turn token usage so
metrics can compute trajectory length, perfect-cache cost and behaviour statistics.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from engram_repro.env.evidence import EvidenceIndex
from engram_repro.env.prompts import EVIDENCE_FINAL, FINAL_FORMAT, research_messages
from engram_repro.env.tools import SEARCH_SCHEMA, TOOL_SCHEMAS, Workspace


FORCE_ANSWER = ("Your search budget is used up. Do not call tools. Write your final answer now in the required "
                "format (## Qualifying matters, then ## Answer), based on what you found.")
ANSWER_HEADERS = re.compile(r"^\s*#{1,6}[ \t]*(qualifying matters|answer)[ \t]*:?[ \t]*$", re.I | re.M)
CHECK_ANSWER = ("Review your previous answer against the document excerpts and file reads above. Check each proposed matter "
                "against every condition in the original request, and make sure its cited document actually supports the finding. "
                "Omit speculative or excluded matters from the qualifying list. If the task requires a count, a comparison, or "
                "specific documents, include them based on the evidence reviewed. Return the complete revised answer now, "
                "with `## Qualifying matters` and `## Answer` and a source path for each verified matter.")


def canonical_answer(answer: str) -> str:
    """Ensure the two sections exist without inserting any findings or citations."""
    if FINAL_FORMAT.search(answer):
        return answer
    sections = list(ANSWER_HEADERS.finditer(answer))
    matters, body = [], [answer[:sections[0].start()] if sections else answer]
    for i, heading in enumerate(sections):
        end = sections[i + 1].start() if i + 1 < len(sections) else len(answer)
        (matters if heading.group(1).lower() == "qualifying matters" else body).append(answer[heading.end():end])
    rendered_matters = "\n".join(text.strip() for text in matters if text.strip())
    rendered_body = "\n\n".join(text.strip() for text in body if text.strip())
    return f"## Qualifying matters\n{rendered_matters}\n\n## Answer\n{rendered_body}"


@dataclass
class Transcript:
    task_id: str
    model: str
    messages: list[dict] = field(default_factory=list)
    usage: list[dict] = field(default_factory=list)  # per turn: prompt_tokens, completion_tokens
    answer: str = ""
    finish_reason: str = ""
    n_tool_calls: int = 0
    n_tool_errors: int = 0
    n_parse_failures: int = 0
    seconds: float = 0.0
    native_format: bool | None = None
    review: list[dict] = field(default_factory=list)

    @property
    def trajectory_tokens(self) -> int:
        """Length of the full agent trajectory = final context length (Post 1's 'inference tokens')."""
        if not self.usage:
            return 0
        last = self.usage[-1]
        return last["prompt_tokens"] + last["completion_tokens"] + sum(
            stage["usage"]["prompt_tokens"] + stage["usage"]["completion_tokens"] for stage in self.review)

    def to_json(self) -> dict:
        d = asdict(self)
        d["trajectory_tokens"] = self.trajectory_tokens
        return d


def _call_tool(ws: Workspace, name: str, args_s: str, index: EvidenceIndex | None = None) -> tuple[str, bool]:
    try:
        args = json.loads(args_s) if isinstance(args_s, str) else dict(args_s)
    except json.JSONDecodeError:
        return "error: tool arguments are not valid JSON", True
    try:
        if name == "bash":
            return ws.bash(str(args["command"])), False
        if name == "read":
            return ws.read(str(args["path"]), int(args.get("offset", 1)), int(args.get("limit", 400))), False
        if name == "search" and index is not None:
            return index.search(str(args["query"]), int(args.get("limit", 8)), str(args.get("matter_id", ""))), False
        return f"error: unknown tool {name}", True
    except (KeyError, TypeError, ValueError) as e:
        return f"error: bad arguments for {name}: {e}", True


def run_episode(
    client: Any,
    model: str,
    task: dict,
    workspace: Workspace,
    max_turns: int = 32,
    max_context: int = 48_000,
    max_tokens_per_turn: int = 4096,
    temperature: float = 0.7,
    top_p: float = 0.8,
    extra_body: dict | None = None,
    time_limit_s: float = 1200,
    index: EvidenceIndex | None = None,
    typed_tools_only: bool = False,
    first_search: bool = False,
) -> Transcript:
    t0 = time.time()
    tr = Transcript(task_id=task["id"], model=model)
    msgs = research_messages(task, index, typed_tools_only=typed_tools_only)
    tool_schemas = TOOL_SCHEMAS + [SEARCH_SCHEMA] if index else TOOL_SCHEMAS
    if typed_tools_only:
        tool_schemas = [schema for schema in tool_schemas if schema["function"]["name"] != "bash"]
    tool_results = set()
    for _turn in range(max_turns):
        if time.time() - t0 > time_limit_s:
            tr.finish_reason = "time_limit"
            break
        options = {"tool_choice": {"type": "function", "function": {"name": "search"}}} if first_search and _turn == 0 else {}
        resp = client.chat.completions.create(
            model=model, messages=msgs, tools=tool_schemas, temperature=temperature, top_p=top_p,
            max_tokens=max_tokens_per_turn, extra_body=extra_body or {}, **options,
        )
        choice = resp.choices[0]
        u = resp.usage
        tr.usage.append({"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens})
        m = choice.message
        msg: dict = {"role": "assistant", "content": m.content or ""}
        reasoning = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None)
        if reasoning:
            msg["reasoning_content"] = reasoning
        calls = m.tool_calls or []
        if calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls
            ]
        msgs.append(msg)
        if not calls:
            # A message that *looks* like an attempted tool call but was not parsed counts as a parse failure.
            if "<tool_call>" in (m.content or "") or "<function=" in (m.content or ""):
                tr.n_parse_failures += 1
            tr.answer = m.content or ""
            tr.finish_reason = "answer" if choice.finish_reason == "stop" else f"stop:{choice.finish_reason}"
            break
        for c in calls:
            arguments = c.function.arguments
            key = (c.function.name, arguments if isinstance(arguments, str) else json.dumps(arguments, sort_keys=True))
            if index and key in tool_results:
                out, err = "These exact arguments were already used. Check the preceding result or try narrower terms.", False
            else:
                out, err = _call_tool(workspace, c.function.name, c.function.arguments, index)
                if index:
                    tool_results.add(key)
            tr.n_tool_calls += 1
            tr.n_tool_errors += err or out.startswith("error:")
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": out})
        if tr.usage[-1]["prompt_tokens"] + tr.usage[-1]["completion_tokens"] > max_context:
            tr.finish_reason = "context_limit"
            break
    else:
        tr.finish_reason = "max_turns"
    if tr.finish_reason in ("max_turns", "context_limit", "time_limit") or (index and not FINAL_FORMAT.search(tr.answer)):
        # Budget exhausted: ask once for the final answer without tools, so every run yields a response.md.
        msgs.append({"role": "user", "content": EVIDENCE_FINAL if index else FORCE_ANSWER})
        resp = client.chat.completions.create(
            model=model, messages=msgs, temperature=temperature, top_p=top_p,
            max_tokens=max_tokens_per_turn, extra_body=extra_body or {},
        )
        u = resp.usage
        tr.usage.append({"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens})
        final_text = resp.choices[0].message.content or ""
        msgs.append({"role": "assistant", "content": final_text})
        if final_text.strip() or not index:
            tr.answer = final_text
    if index:
        tr.native_format = FINAL_FORMAT.search(tr.answer) is not None
        tr.answer = canonical_answer(tr.answer)
    tr.messages = msgs
    tr.seconds = round(time.time() - t0, 1)
    return tr


def revise_answer(client: Any, model: str, source: dict, extra_body: dict) -> dict:
    """Ask the same policy to check its answer against its existing research trajectory."""
    started = time.monotonic()
    messages = list(source["messages"])
    messages.append({"role": "user", "content": CHECK_ANSWER})
    result = client.chat.completions.create(model=model, messages=messages, temperature=0.0, max_tokens=1800,
                                            extra_body=extra_body)
    content = result.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": content})
    usage = {"prompt_tokens": result.usage.prompt_tokens, "completion_tokens": result.usage.completion_tokens}
    picked = content.strip() or source["answer"]
    return {**source, "model": model, "messages": messages, "usage": [*source["usage"], usage],
            "answer": canonical_answer(picked), "trajectory_tokens": sum(usage.values()),
            "seconds": round(source["seconds"] + time.monotonic() - started, 1),
            "native_format": bool(FINAL_FORMAT.search(content)) if content.strip() else source["native_format"]}
