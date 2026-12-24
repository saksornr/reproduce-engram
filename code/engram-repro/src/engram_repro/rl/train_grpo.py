"""GRPO agent RL (Post 2 recipe, scaled): TRL GRPOTrainer (sync) + vLLM colocate, full fine-tune.

Starts from the Study-High checkpoint, trains on train-split tasks that have reward rules, pushes a
checkpoint to the Hub every `save_steps`, and resumes from the Hub's last-checkpoint if one exists.

Launch (8 GPUs):
  accelerate launch --config_file configs/zero3.yaml -m engram_repro.rl.train_grpo --config configs/grpo.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import yaml


def build_dataset(split_file: str, tasks_dir: str):
    from datasets import Dataset

    from engram_repro.env.evidence import EvidenceIndex
    from engram_repro.env.prompts import research_messages
    from engram_repro.grade.rules import classify, load_tasks

    tasks = load_tasks(Path(tasks_dir).expanduser())
    index_path = os.environ.get("CH_EVIDENCE_DB")
    index = EvidenceIndex(index_path) if index_path else None
    rows = []
    for tid in Path(split_file).read_text().split():
        kinds = [classify(c) for c in tasks[tid]["criteria"]]
        if not os.environ.get("CH_CRITERION_JUDGE_URL") and not any(k is not None and k.kind != "precision" for k in kinds):
            continue  # no rule-gradable criteria -> constant reward, no GRPO signal
        prompt = research_messages(tasks[tid], index, typed_tools_only=os.environ.get("CH_TYPED_TOOLS_ONLY") == "1")
        rows.append({"prompt": prompt, "task_id": tid})
    return Dataset.from_list(rows)


def resume_checkpoint(hub_repo: str, local_dir: str) -> str | None:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    try:
        files = api.list_repo_files(hub_repo)
    except Exception:  # noqa: BLE001 - repo does not exist yet
        return None
    if not any(f.startswith("last-checkpoint/") for f in files):
        return None
    path = snapshot_download(hub_repo, allow_patterns=["last-checkpoint/*"], local_dir=local_dir)
    return str(Path(path) / "last-checkpoint")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume-from-checkpoint", type=Path)
    ap.add_argument("--local-only", action="store_true", help="Save all checkpoints locally, with Hub uploads disabled.")
    ap.add_argument("--force-final", action="store_true", help="Request an answer-only turn after the tool budget.")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    if a.local_only:
        cfg["hub_repo"] = None
    elif cfg.get("hub_repo") and os.environ.get("GRPO_REPO"):
        cfg["hub_repo"] = os.environ["GRPO_REPO"]

    os.environ["CH_MAX_TOOL_CALLS"] = str(cfg["max_turns"])

    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from engram_repro.env.workspace_env import IndexedLawFirmEnv, IndexedReadEnv, LawFirmEnv, law_reward

    ds = build_dataset(cfg["split"], cfg["tasks"])
    peft_config = None
    if "lora" in cfg:
        from peft import LoraConfig

        peft_config = LoraConfig(task_type="CAUSAL_LM", bias="none", **cfg["lora"])

    class StepTimer(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            self.started_at = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                print(json.dumps({"optimizer_step": state.global_step,
                                  "wall_seconds": round(time.monotonic() - self.started_at, 2)}), flush=True)

    args = GRPOConfig(
        output_dir=cfg["output_dir"],
        model_init_kwargs=cfg.get("model_init_kwargs"),
        max_steps=a.max_steps or cfg["steps"],
        learning_rate=float(cfg["lr"]), lr_scheduler_type="constant", warmup_steps=0,
        per_device_train_batch_size=cfg["per_device_batch"], gradient_accumulation_steps=cfg["grad_accum"],
        num_generations=cfg["group_size"], max_completion_length=cfg["max_completion_length"],
        max_tool_calling_iterations=cfg["max_turns"],
        temperature=0.7, top_p=0.8, top_k=20, beta=0.0, loss_type=cfg.get("loss_type", "dapo"),
        generation_kwargs=cfg.get("generation_kwargs"),
        mask_truncated_completions=True,
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=True, vllm_mode="colocate", vllm_enable_sleep_mode=True,
        vllm_gpu_memory_utilization=cfg.get("vllm_mem", 0.35), vllm_max_model_length=cfg["max_model_len"],
        bf16=True, gradient_checkpointing=True, logging_steps=1, log_completions=True, num_completions_to_print=1,
        save_strategy="steps", save_steps=cfg["save_steps"], save_total_limit=cfg.get("save_total_limit", 2),
        push_to_hub=bool(cfg.get("hub_repo")), hub_model_id=cfg.get("hub_repo"),
        hub_strategy=cfg.get("hub_strategy", "checkpoint"),
        hub_private_repo=True, report_to="none", seed=0,
    )
    trainer_class = GRPOTrainer
    if a.force_final:
        from engram_repro.rl.budget import BudgetedGRPOTrainer

        trainer_class = BudgetedGRPOTrainer
    environment = LawFirmEnv
    if os.environ.get("CH_EVIDENCE_DB"):
        environment = IndexedReadEnv if os.environ.get("CH_TYPED_TOOLS_ONLY") == "1" else IndexedLawFirmEnv
    trainer = trainer_class(model=cfg["model"], reward_funcs=[law_reward], args=args, train_dataset=ds,
                            environment_factory=environment,
                            peft_config=peft_config, callbacks=[StepTimer()])
    if peft_config is not None and "lora_base" in cfg:
        for adapter in trainer.model.peft_config.values():
            adapter.base_model_name_or_path = cfg["lora_base"]["repo"]
            adapter.revision = cfg["lora_base"]["revision"]
    ckpt = str(a.resume_from_checkpoint) if a.resume_from_checkpoint else None
    if ckpt is None and cfg.get("hub_repo") and cfg.get("resume_from_hub", True):
        ckpt = resume_checkpoint(cfg["hub_repo"], cfg["output_dir"] + "/hub")
    print(json.dumps({"train_tasks": len(ds), "model": cfg["model"], "resume_from": ckpt}), flush=True)
    trainer.train(resume_from_checkpoint=ckpt)
    if ckpt:
        print(f"resumed from {ckpt}", flush=True)
    trainer.save_model(cfg["output_dir"] + "/final")
    if trainer.accelerator.is_main_process and cfg.get("hub_repo"):
        trainer.push_to_hub(commit_message="final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
