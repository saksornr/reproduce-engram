"""Pi-style read-only tools over the C&H markdown workspace.

Two tools, identical for every model and run:
  bash(command)                  runs in /workspace (cwd), 30 s timeout, read-only intent
  read(path, offset=1, limit=400) returns numbered lines of one file

Every result is cut to MAX_TOOL_TOKENS (~4 chars/token) with a Pi-style notice so the agent
knows output was truncated and can narrow its query.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

MAX_TOOL_TOKENS = 4000
CHARS_PER_TOKEN = 4
MAX_CHARS = MAX_TOOL_TOKENS * CHARS_PER_TOKEN
TIMEOUT_S = 30
# Commands that could modify the workspace or reach the network are refused outright. The workspace
# is also made read-only (chmod -R a-w) in jobs; this list is a second guard for local runs.
FORBIDDEN = ("rm ", "mv ", "cp ", "chmod", "chown", "dd ", "tee ", "curl", "wget", "ssh", "python", "perl",
             "pip ", "truncate", "mkfs", "kill", "sed -i")


def truncate(text: str, max_chars: int = MAX_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    kept, size = [], 0
    for ln in lines:
        if size + len(ln) + 1 > max_chars:
            break
        kept.append(ln)
        size += len(ln) + 1
    if not kept:  # one enormous line
        return text[:max_chars] + f"\n[Output truncated: showing {max_chars} of {len(text)} chars. Narrow your query.]"
    return "\n".join(kept) + (
        f"\n[Showing lines 1-{len(kept)} of {len(lines)} ({max_chars // CHARS_PER_TOKEN} token limit). Narrow your query.]"
    )


class Workspace:
    def __init__(self, root: str | os.PathLike, max_chars: int = MAX_CHARS, timeout_s: int = TIMEOUT_S):
        self.root = Path(root).expanduser().resolve()
        self.max_chars = max_chars
        self.timeout_s = timeout_s
        self.bwrap = os.environ.get("CH_BWRAP")

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        p = (self.root / p.relative_to("/workspace")) if p.is_absolute() and str(p).startswith("/workspace") else (
            p if p.is_absolute() else self.root / p)
        p = p.resolve()
        if self.root not in p.parents and p != self.root:
            raise PermissionError(f"path outside workspace: {path}")
        return p

    def bash(self, command: str) -> str:
        low = f" {command} "
        bad = [f for f in FORBIDDEN if f in low]
        stripped = re.sub(r"\d?>\s*/dev/null|\d?>&\d", "", command)
        if ">" in stripped:
            bad.append(">")
        if bad:
            return f"error: command refused (read-only workspace; not allowed: {bad[0].strip()})"
        try:
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C.UTF-8", "HOME": "/tmp"}
            if self.bwrap:
                argv = [
                    self.bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
                    "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                    "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                    "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", str(Path(self.bwrap).parent), "/tools",
                    "--ro-bind", str(self.root), "/workspace", "--chdir", "/workspace",
                    "--setenv", "PATH", "/tools:/usr/bin:/bin", "/bin/bash", "-c", command,
                ]
            else:
                # The job container maps the virtual workspace path onto its read-only corpus.
                cmd = command.replace("/workspace", shlex.quote(str(self.root)))
                argv = ["bash", "-c", cmd]
            r = subprocess.run(argv, cwd=self.root, capture_output=True, text=True,
                               timeout=self.timeout_s, env=env)
            out = r.stdout.replace(str(self.root), "/workspace")
            if r.stderr:
                out += ("\n" if out else "") + "[stderr] " + r.stderr.replace(str(self.root), "/workspace")[:2000]
            if not out.strip():
                out = f"(no output, exit code {r.returncode})"
            return truncate(out, self.max_chars)
        except subprocess.TimeoutExpired:
            return f"error: command timed out after {self.timeout_s}s; narrow it (e.g. limit to one matter folder)"

    def read(self, path: str, offset: int = 1, limit: int = 400) -> str:
        try:
            p = self._resolve(path)
        except PermissionError as e:
            return f"error: {e}"
        if p.is_dir():
            return "error: is a directory; use bash with ls"
        if not p.exists():
            return f"error: no such file: {path}"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        offset = max(1, int(offset))
        limit = max(1, int(limit))
        chunk = lines[offset - 1: offset - 1 + limit]
        body = "\n".join(f"{i}\t{ln}" for i, ln in enumerate(chunk, offset))
        end = offset - 1 + len(chunk)
        if end < len(lines):
            body += f"\n[Showing lines {offset}-{end} of {len(lines)}. Use offset={end + 1} to continue.]"
        return truncate(body, self.max_chars)


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a read-only shell command in /workspace (rg, grep, find, ls, cat, head, tail, wc, "
                           "jq, awk, sed -n, sort, uniq, comm). 30 s timeout; output is truncated at ~4000 tokens.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a workspace file with line numbers. offset is 1-based; limit is the number of lines.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "offset": {"type": "integer"},
                               "limit": {"type": "integer"}},
                "required": ["path"],
            },
        },
    },
]

SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Rank raw documents by query and return document paths and excerpts.",
        "parameters": {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "string", "description": "Short query with characteristic terms or a client name."},
            "limit": {"type": "integer", "description": "Maximum number of documents.", "default": 8},
            "matter_id": {"type": "string", "description": "Optional exact matter identifier.", "default": ""},
        }},
    },
}
