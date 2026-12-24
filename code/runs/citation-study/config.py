"""Shared paths and reproducible inputs for the citation experiment."""
import hashlib
import json
import os
from pathlib import Path
from common import BASE, DEV, FRESH, OLD, ROOT, STUDY, TEST, TRAIN, file, load, request, save, template, usage

HERE = Path(__file__).resolve().parent
OLD_RUN = HERE.parent / "list-correction"
PARENT = ROOT / "checkpoints/list-correction/step-36"
MODELS = ROOT / "checkpoints/citation-study"
local = Path((ROOT / "runtime/local-corpus.path").read_text().strip()) / "workspace"
WORK = local if local.is_dir() else ROOT / "data/workspace"
DB = HERE / "sources.sqlite3"
ARMS = ["writer", "frozen", "trained", "rescue", "wider"]

def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def write_rows(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        for record in data:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)

def stable(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")

def engine():
    from vllm import LLM
    return LLM(model=str(BASE), language_model_only=True, enable_lora=True,
               max_lora_rank=16, max_model_len=24576, max_num_seqs=32,
               kv_cache_memory_bytes=3 * 1024**3, gpu_memory_utilization=.24, seed=79)

