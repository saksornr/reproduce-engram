"""Study SFT: full fine-tune of Qwen3.5-4B on self-study items (+10% replay of its own train-task tool use).

Checkpoints at 1/3, 2/3 and 3/3 of the steps are pushed as branches low/med/high of --hub-repo.
Launch (8 GPUs):  accelerate launch --config_file configs/zero3.yaml -m engram_repro.study.sft --config configs/sft.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import yaml


def load_rows(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def replay_rows(paths: list[str], min_rule_pass: float = 0.5) -> list[dict]:
    """Base-model transcripts on TRAIN tasks that scored well under the rule grader (rejection sampling)."""
    from engram_repro.env.prompts import SYSTEM_PROMPT  # noqa: F401  (system prompt is inside the transcript)

    out = []
    for p in paths:
        for t in load_rows(p):
            v = [x for x in (t.get("rules") or {}).values() if x is not None]
            if not v or sum(v) / len(v) < min_rule_pass:
                continue
            msgs = []
            for m in t["messages"]:
                m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id")}
                for tc in m.get("tool_calls", []) or []:
                    if isinstance(tc["function"]["arguments"], str):
                        try:
                            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
                        except json.JSONDecodeError:
                            pass
                msgs.append(m)
            out.append({"messages": msgs, "src": "replay"})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="override, for smoke tests")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    if cfg.get("hub_repo") and os.environ.get("STUDY_REPO"):
        cfg["hub_repo"] = os.environ["STUDY_REPO"]

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    from engram_repro.env.tools import TOOL_SCHEMAS

    rows = [{"messages": r["messages"]} for r in load_rows(cfg["data"])]
    rep = replay_rows(cfg.get("replay", []))
    rng = random.Random(0)
    n_rep = min(len(rep), int(cfg.get("replay_frac", 0.1) * len(rows) / (1 - cfg.get("replay_frac", 0.1))))
    for r in rows:
        r["tools"] = []  # study QA: no tool schema in the prompt (halves SFT tokens)
    rows += [{"messages": r["messages"], "tools": TOOL_SCHEMAS} for r in rng.sample(rep, n_rep)] if rep else []
    for r in rows:
        r["chat_template_kwargs"] = {"enable_thinking": False}
    rng.shuffle(rows)
    ds = Dataset.from_list(rows)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    per_step = cfg["per_device_batch"] * cfg["grad_accum"] * world
    total = a.max_steps or math.ceil(len(rows) * cfg["epochs"] / per_step)
    save_every = max(1, math.ceil(total / 3))
    out_dir = cfg["output_dir"]
    args = SFTConfig(
        output_dir=out_dir, num_train_epochs=cfg["epochs"], max_steps=total,
        per_device_train_batch_size=cfg["per_device_batch"], gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=float(cfg["lr"]), lr_scheduler_type="cosine", weight_decay=0.0,
        bf16=True, gradient_checkpointing=True, logging_steps=5, save_strategy="steps", save_steps=save_every,
        save_only_model=True, max_length=cfg["max_length"], assistant_only_loss=True, packing=False,
        report_to="none", dataset_num_proc=8,
    )
    trainer = SFTTrainer(model=cfg["model"], args=args, train_dataset=ds)
    pusher = PushOnSave(trainer, cfg["hub_repo"], out_dir) if cfg.get("hub_repo") else None
    if pusher:
        trainer.add_callback(pusher)
    print(json.dumps({"rows": len(rows), "replay": n_rep, "steps": total, "save_every": save_every}), flush=True)
    trainer.train()
    trainer.save_model(f"{out_dir}/final")
    if trainer.accelerator.is_main_process:
        trainer.processing_class.save_pretrained(f"{out_dir}/final")
        for f in (pusher.futures if pusher else []):
            f.result()
        print("all study checkpoints pushed", flush=True)
    return 0


try:
    from transformers import TrainerCallback
except ImportError:  # local tests without transformers
    TrainerCallback = object


class PushOnSave(TrainerCallback):
    """Push each saved checkpoint right away (1st -> low, 2nd -> med, 3rd -> high), so a job that is
    stopped or times out keeps every finished study level."""

    BRANCHES = ["low", "med", "high"]

    def __init__(self, trainer, repo: str, out_dir: str):
        self.trainer, self.repo, self.out_dir, self.n, self.futures = trainer, repo, out_dir, 0, []

    def on_save(self, args, state, control, **kw):
        if self.n >= len(self.BRANCHES):
            return
        branch = self.BRANCHES[self.n]
        self.n += 1
        if not self.trainer.accelerator.is_main_process:
            return
        from huggingface_hub import HfApi

        path = Path(self.out_dir) / f"checkpoint-{state.global_step}"
        self.trainer.processing_class.save_pretrained(path)
        api = HfApi()
        api.create_repo(self.repo, private=True, exist_ok=True)
        api.create_branch(self.repo, branch=branch, exist_ok=True)
        # Non-blocking upload so training continues; main() waits for all uploads at the end.
        self.futures.append(api.upload_folder(folder_path=str(path), repo_id=self.repo, revision=branch, run_as_future=True,
                            ignore_patterns=["optimizer*", "rng_state*", "scheduler*", "global_step*", "*.pt"]))
        print(f"pushing {path} -> {self.repo}@{branch}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
