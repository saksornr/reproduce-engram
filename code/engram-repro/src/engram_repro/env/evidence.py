"""Full-text search over the raw, read-only C&H document corpus."""

from __future__ import annotations

import argparse
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


WORD = re.compile(r"[a-z0-9]+", re.I)
STOP_WORDS = set("""
a an and are as at be been being both but by can could did do does doing each else ever every find for from
had has have how i if in include into is it just kind like list look lot many matter matters may me more most
much my need no not of on one or other our out over please pull really report see she should show so some
still such take than that the their them then there these they thing this those through to too under up us use
using very want was we were what when where whether which who why will with would write yes you your
answer cases case complete doc docs document documents examples files firm found info know looking past
point prior question record records related research search team work across contain containing involves
involved involving includes included includes mentioned naming prepare preparing put putting help tell give
read results user varies every examples playbook drafting updating pitch checking see identifying original
""".split())


def build_index(workspace: Path, db: Path) -> int:
    paths = sorted(workspace.glob("matters/*/**/*.md"))
    if not paths:
        raise ValueError(f"No Markdown documents under {workspace / 'matters'}")
    tmp = db.with_suffix(".building.sqlite3")
    if tmp.exists():
        raise FileExistsError(tmp)
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(tmp)) as conn, conn:
        conn.execute("CREATE VIRTUAL TABLE docs USING fts5(path, matter UNINDEXED, title, body, tokenize='porter unicode61')")
        for path in paths:
            rel = path.relative_to(workspace)
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            title = lines[0].lstrip("# ") if lines else path.stem
            start = 2 if len(lines) >= 2 and lines[1].startswith("matter:") else 0
            conn.execute("INSERT INTO docs VALUES (?, ?, ?, ?)", (str(rel), rel.parts[1], title, "\n".join(lines[start:])))
    tmp.replace(db)
    return len(paths)


class EvidenceIndex:
    """Document ranking with a per-matter cap to keep the initial search diverse."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"

    def search(self, query: str, limit: int = 12, matter_id: str = "") -> str:
        hits = self.hits(query, limit, matter_id)
        return "\n\n".join(hit.render() for hit in hits) or "No documents matched the query."

    def hits(self, query: str, limit: int = 12, matter_id: str = "") -> list[EvidenceHit]:
        words = WORD.findall(query.lower())[:100]
        terms = list(dict.fromkeys(w for w in words if w not in STOP_WORDS and len(w) >= 2))[:28]
        if not terms:
            return []
        phrases = list(dict.fromkeys(f"{a} {b}" for a, b in zip(words, words[1:]) if a in terms and b in terms))[:22]
        expression = " OR ".join(f'"{x}"' for x in terms + phrases)
        limit = max(1, min(int(limit), 30))
        with closing(sqlite3.connect(self.path, uri=True)) as conn:
            docs = conn.execute(
                "SELECT path, matter, snippet(docs, 3, '', '', ' … ', 63) "
                "FROM docs WHERE docs MATCH ? AND (? = '' OR matter = ?) "
                "ORDER BY bm25(docs, 3, 0, 4, 1) LIMIT ?", (expression, matter_id, matter_id, max(128, limit * 6)),
            ).fetchall()
        selected, later, seen = [], [], set()
        for path, matter, snippet in docs:
            row = EvidenceHit(matter, f"/workspace/{path}", " ".join(snippet.split()))
            if matter not in seen or matter_id:
                selected.append(row)
                seen.add(matter)
            else:
                later.append(row)
        return (selected + later)[:limit]


@dataclass(frozen=True)
class EvidenceHit:
    matter: str
    path: str
    excerpt: str

    def render(self) -> str:
        return f"{self.matter} | {self.path}\n{self.excerpt}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workspace", type=Path)
    ap.add_argument("db", type=Path)
    a = ap.parse_args()
    print(f"Indexed {build_index(a.workspace, a.db):,} raw documents in {a.db}")


if __name__ == "__main__":
    main()
