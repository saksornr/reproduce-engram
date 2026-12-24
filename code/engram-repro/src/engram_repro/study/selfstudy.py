"""Self-study data generation (our approximation of Post 1's "study" phase; Cartridges / Active Reading style).

For every document chunk (<= CHUNK_CHARS), the model being trained (Qwen3.5-4B) sees the chunk and its
matter/path header and writes 6 study items. The student is later trained on (question -> answer)
WITHOUT the chunk in context, i.e. sequence-level context distillation into the weights.
Programmatic items (no generation) add the file listing of each matter.

    python -m engram_repro.study.selfstudy gen --base-url URL [URL...] --model Qwen/Qwen3.5-4B \
        --workspace /workspace --out data/selfstudy.jsonl [--limit-chunks 20]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CHUNK_CHARS = 20_000  # ~5-6k tokens
STUDY_SYSTEM = ("You are the knowledge assistant of the law firm Calderwood & Harkness LLP. "
                "Answer from what you know about the firm's matters and documents.")

GEN_PROMPT = """You are studying a document from the files of the law firm Calderwood & Harkness LLP so that
you can later answer questions about the firm's work WITHOUT seeing the document again.

Matter: {matter}    File: {path}    (part {part} of {parts})
<document>
{text}
</document>

Write exactly 6 study items as a JSON list of objects {{"q": ..., "a": ...}}:
1-3. Three factual questions about specific facts in this document (parties, amounts, dates, terms, outcomes,
     regulators, courts). Each question MUST name the matter id {matter} and the client or parties.
4.   "Which file in matter {matter} covers <topic of this document>?" answered with the path {path} and one
     sentence on its contents.
5.   A matter card: "What do you know about matter {matter}?" answered with practice area, client, parties,
     status, key dates and outcome as far as this document shows.
6.   A cross-reference question about which other documents, parties or events this document relates to.
Answers must be complete sentences that restate the matter id. Output the JSON list only."""


def chunks_of(text: str, size: int = CHUNK_CHARS) -> list[str]:
    if len(text) <= size:
        return [text]
    out, cur = [], []
    n = 0
    for para in text.split("\n"):
        if n + len(para) > size and cur:
            out.append("\n".join(cur))
            cur, n = [], 0
        cur.append(para[:size])
        n += len(para) + 1
    if cur:
        out.append("\n".join(cur))
    return out


def iter_chunks(workspace: Path):
    for p in sorted((workspace / "matters").rglob("*.md")):
        rel = p.relative_to(workspace)
        matter = rel.parts[1]
        text = p.read_text(encoding="utf-8", errors="replace")
        cs = chunks_of(text)
        for i, c in enumerate(cs, 1):
            yield {"matter": matter, "path": "/".join(rel.parts[2:]).replace(".md", f".{orig_ext(text)}"),
                   "part": i, "parts": len(cs), "text": c}


def orig_ext(text: str) -> str:
    m = re.match(r"# .*\.(docx|eml|xlsx|pptx)\b", text)
    return m.group(1) if m else "docx"


def parse_items(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [{"q": str(x["q"]).strip(), "a": str(x["a"]).strip()} for x in items
            if isinstance(x, dict) and x.get("q") and x.get("a")]


def programmatic_items(workspace: Path) -> list[dict]:
    items = []
    for mdir in sorted((workspace / "matters").iterdir()):
        files = sorted(str(p.relative_to(mdir)) for p in mdir.rglob("*.md"))
        listing = "\n".join(f.replace(".md", "") for f in files)
        items.append({"q": f"List the files in matter {mdir.name}.", "a": f"Matter {mdir.name} contains:\n{listing}",
                      "src": "listing"})
        folders = sorted({f.split("/")[0] for f in files if "/" in f})
        items.append({"q": f"What folders does matter {mdir.name} have?",
                      "a": f"Matter {mdir.name} has the folders: " + ", ".join(folders) + ".", "src": "listing"})
    return items


def to_sft(item: dict) -> dict:
    return {"messages": [{"role": "system", "content": STUDY_SYSTEM}, {"role": "user", "content": item["q"]},
                         {"role": "assistant", "content": item["a"]}]}


def main(argv: list[str] | None = None) -> int:
    from openai import OpenAI

    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen")
    g.add_argument("--base-url", nargs="+", required=True)
    g.add_argument("--model", default="Qwen/Qwen3.5-4B")
    g.add_argument("--workspace", type=Path, default=Path("/workspace"))
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--limit-chunks", type=int, default=None)
    g.add_argument("--concurrency", type=int, default=256)
    g.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    chunks = list(iter_chunks(a.workspace))
    if a.limit_chunks:
        random.Random(a.seed).shuffle(chunks)
        chunks = chunks[: a.limit_chunks]
    clients = [OpenAI(base_url=u, api_key="EMPTY", timeout=600) for u in a.base_url]
    t0 = time.time()

    def gen(k_c):
        k, c = k_c
        r = clients[k % len(clients)].chat.completions.create(
            model=a.model, temperature=0.7, top_p=0.8, max_tokens=1500,
            messages=[{"role": "user", "content": GEN_PROMPT.format(**c)}],
            extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}})
        return c, parse_items(r.choices[0].message.content), r.usage.completion_tokens

    a.out.parent.mkdir(parents=True, exist_ok=True)
    n_items = n_tok = n_bad = 0
    with open(a.out, "w") as f, ThreadPoolExecutor(a.concurrency) as ex:
        futs = [ex.submit(gen, kc) for kc in enumerate(chunks)]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                c, items, ntok = fu.result()
            except Exception as e:  # noqa: BLE001
                n_bad += 1
                print(f"gen failed: {e}", flush=True)
                continue
            n_tok += ntok
            n_bad += not items
            for it in items:
                f.write(json.dumps({**to_sft(it), "matter": c["matter"], "path": c["path"], "src": "selfstudy"}) + "\n")
                n_items += 1
            if i % 500 == 0:
                print(f"{i}/{len(chunks)} chunks, {n_items} items, {n_tok} gen tokens, {time.time() - t0:.0f}s", flush=True)
        for it in ([] if a.limit_chunks else programmatic_items(a.workspace)):
            f.write(json.dumps({**to_sft(it), "src": it["src"]}) + "\n")
            n_items += 1
    print(json.dumps({"chunks": len(chunks), "items": n_items, "gen_tokens": n_tok, "unparsed_chunks": n_bad,
                      "seconds": round(time.time() - t0)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
