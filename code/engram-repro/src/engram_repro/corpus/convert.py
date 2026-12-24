"""Convert the Harvey C&H document store (docx/eml/xlsx/pptx) into a markdown workspace.

Layout produced:
    <out>/matters/<matter-id>/<relative path>.md   (original extension replaced by .md)
    <out>/manifest.jsonl                             one record per source file

Each markdown file starts with a two-line header so a reader always knows the original file:
    # <original filename>
    matter: <matter-id>

Usage:
    python -m engram_repro.corpus.convert --src ~/data/harvey-labs/tasks/firm-knowledge/dms \
        --out ~/data/workspace --tokenizer ~/data/qwen_tokenizer.json --workers 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

EXTS = {".docx", ".eml", ".xlsx", ".pptx"}

_md = None
_tok = None


def _init(tokenizer_path: str | None) -> None:
    global _md, _tok
    from markitdown import MarkItDown

    _md = MarkItDown()
    if tokenizer_path:
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(tokenizer_path)


def md_relpath(rel: Path) -> Path:
    """matters/1001-00001/Engagement/letter.docx -> matters/1001-00001/Engagement/letter.md"""
    return rel.with_suffix(".md")


def matter_id_of(rel: Path) -> str:
    parts = rel.parts
    return parts[1] if parts and parts[0] == "matters" and len(parts) > 1 else ""


def render(rel: Path, body: str) -> str:
    return f"# {rel.name}\nmatter: {matter_id_of(rel)}\n\n{body.strip()}\n"


def convert_one(args: tuple[str, str, str]) -> dict:
    src_root, out_root, rel_s = args
    rel = Path(rel_s)
    src = Path(src_root) / rel
    dst = Path(out_root) / md_relpath(rel)
    rec = {
        "matter_id": matter_id_of(rel),
        "path": str(md_relpath(rel)),
        "orig_path": str(rel),
        "orig_ext": rel.suffix.lstrip("."),
        "n_tokens": None,
        "error": None,
    }
    try:
        if dst.exists() and dst.stat().st_size > 0:
            text = dst.read_text(encoding="utf-8")
        else:
            body = _md.convert(str(src)).text_content  # type: ignore[union-attr]
            text = render(rel, body)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".md.tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(dst)
        rec["n_chars"] = len(text)
        if _tok is not None:
            rec["n_tokens"] = len(_tok.encode(text).ids)
    except Exception as e:  # noqa: BLE001 - recorded in the manifest, counted as failure
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def list_sources(src_root: Path) -> list[Path]:
    return sorted(
        p.relative_to(src_root)
        for p in src_root.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTS
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json for token counts")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N files")
    a = ap.parse_args(argv)

    src = a.src.expanduser()
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rels = list_sources(src)
    if a.limit:
        rels = rels[: a.limit]
    t0 = time.time()
    recs = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.tokenizer,)) as ex:
        jobs = [(str(src), str(out), str(r)) for r in rels]
        for i, rec in enumerate(ex.map(convert_one, jobs, chunksize=8), 1):
            recs.append(rec)
            if i % 500 == 0:
                print(f"{i}/{len(rels)} files, {time.time() - t0:.0f}s", flush=True)
    with open(out / "manifest.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    fails = [r for r in recs if r["error"]]
    toks = sum(r["n_tokens"] or 0 for r in recs)
    print(
        json.dumps(
            {
                "files": len(recs),
                "failures": len(fails),
                "matters": len({r["matter_id"] for r in recs}),
                "tokens": toks,
                "seconds": round(time.time() - t0),
            }
        )
    )
    for r in fails[:20]:
        print("FAIL", r["orig_path"], r["error"], file=sys.stderr)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
