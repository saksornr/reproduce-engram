from engram_repro.env.tools import MAX_CHARS, Workspace, truncate


def test_bash_runs_in_workspace(mini_ws):
    ws = Workspace(mini_ws)
    out = ws.bash("rg -il 'second request' matters")
    assert "matters/1003-00001/Antitrust/second-request-strategy-memo.md" in out
    assert str(mini_ws) not in out


def test_bash_refuses_writes(mini_ws):
    ws = Workspace(mini_ws)
    assert ws.bash("echo hi > x.txt").startswith("error: command refused")
    assert ws.bash("rm -rf matters").startswith("error: command refused")
    assert not ws.bash("ls matters 2>/dev/null").startswith("error")


def test_read_offsets_and_truncation(mini_ws):
    ws = Workspace(mini_ws)
    out = ws.read("/workspace/matters/1003-00001/Antitrust/second-request-strategy-memo.md", 1, 5)
    assert out.splitlines()[0] == "1\t# second-request-strategy-memo.docx"
    assert "Use offset=6" in out
    assert ws.read("../../etc/passwd").startswith("error")


def test_truncate_notice():
    text = "\n".join("x" * 100 for _ in range(1000))
    out = truncate(text)
    assert len(out) <= MAX_CHARS + 200 and "[Showing lines 1-" in out


def test_env_budget_note(mini_ws, monkeypatch):
    from engram_repro.env import workspace_env as we
    monkeypatch.setattr(we, "MAX_CALLS", 4)
    env = we.LawFirmEnv(str(mini_ws)); env.reset(task_id="001")
    assert "Tool budget" not in env.bash("ls matters")
    assert "2 call(s) left" in env.bash("ls matters")
