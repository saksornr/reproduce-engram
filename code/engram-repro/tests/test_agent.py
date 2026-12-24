"""Stub-client episode: the agent loop calls tools, records usage and grades the answer."""
from types import SimpleNamespace as NS

from engram_repro.env.agent import run_episode
from engram_repro.env.tools import Workspace
from engram_repro.grade.rules import grade


class StubClient:
    def __init__(self, script):
        self.script = list(script)
        self.chat = NS(completions=NS(create=self.create))
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        content, tool = self.script.pop(0)
        tcs = [NS(id="c1", function=NS(name=tool[0], arguments=tool[1]))] if tool else None
        msg = NS(content=content, tool_calls=tcs, reasoning_content=None)
        n = sum(len(str(m.get("content", ""))) for m in kw["messages"]) // 4
        return NS(choices=[NS(message=msg, finish_reason="tool_calls" if tool else "stop")],
                  usage=NS(prompt_tokens=n, completion_tokens=20))


ANSWER = "## Qualifying matters\n- 1003-00001 — second request — second-request-strategy-memo.docx\n\n## Answer\nOne."


def test_episode_task001(task001, mini_ws):
    client = StubClient([("", ("bash", '{"command": "rg -il \'second request\' matters | head"}')), (ANSWER, None)])
    tr = run_episode(client, "stub-4b", task001, Workspace(mini_ws))
    assert tr.finish_reason == "answer" and tr.n_tool_calls == 1
    assert "second-request-strategy-memo.md" in tr.messages[3]["content"]
    assert tr.trajectory_tokens > 0
    g = grade(task001, tr.answer)
    assert g["verdicts"]["C-001"] and g["verdicts"]["C-004"] and not g["verdicts"]["C-002"]


def test_forced_answer_at_turn_limit(task001, mini_ws):
    script = [("", ("bash", '{"command": "ls matters"}'))] * 3 + [(ANSWER, None)]
    client = StubClient(script)
    tr = run_episode(client, "stub-4b", task001, Workspace(mini_ws), max_turns=3)
    assert tr.finish_reason == "max_turns" and tr.answer == ANSWER
    assert "tools" not in client.calls[-1]


def test_behaviour_metrics(task001, mini_ws):
    from engram_repro.eval.behavior import behaviour

    client = StubClient([("I recall 1003-00001.", ("bash", '{"command": "rg -il \'withdrawal\' matters"}')),
                         ("", ("bash", '{"command": "rg -il \'second request\' matters"}')), (ANSWER, None)])
    tr = run_episode(client, "stub", task001, Workspace(mini_ws)).to_json()
    b = behaviour(tr, task001)
    assert b["first_msg_mentions_gold"] and b["first_call_targeted_search"]
    assert b["turns_to_first_gold"] == 2 and b["matters_per_search"] == 1


def test_indexed_tool_and_format_recovery(task001, mini_ws, tmp_path):
    from engram_repro.env.evidence import EvidenceIndex, build_index

    db = tmp_path / "evidence.sqlite3"
    assert build_index(mini_ws, db) == 1
    search = ("search", '{"query": "second request", "limit": 3}')
    client = StubClient([("", search), ("", search), ("# Qualifying matters\n- 1003-00001\n# Answer\nOne.", None)])
    tr = run_episode(client, "stub", task001, Workspace(mini_ws), max_turns=2,
                     index=EvidenceIndex(db), typed_tools_only=True)
    assert [s["function"]["name"] for s in client.calls[0]["tools"]] == ["read", "search"]
    assert "second-request-strategy-memo.md" in tr.messages[3]["content"]
    assert "already used" in tr.messages[5]["content"]
    assert tr.native_format is False
    assert tr.answer == "## Qualifying matters\n- 1003-00001\n\n## Answer\nOne."
