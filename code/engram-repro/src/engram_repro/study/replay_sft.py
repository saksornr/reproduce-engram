"""Re-run study with LoRA and 40% tool-use replay from the frozen training artifacts."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from shutil import copy2

from engram_repro.env.tools import TOOL_SCHEMAS
from engram_repro.study.sft import load_rows, replay_rows


def replay_windows(messages: list[dict]):
    """Keep the task instructions and two recent turns for each supervised assistant action."""
    turns = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
    for turn, end in enumerate(turns):
        start = turns[max(0, turn - 2)]
        window = [*messages[:2], *messages[start:end + 1]]
        if any(not isinstance(call["function"]["arguments"], dict)
               for message in window for call in (message.get("tool_calls") or [])):
            continue
        yield [{**message, "content": (message.get("content") or "")[:1600]} if message["role"] == "tool" else message
               for message in window]


def encode_example(tokenizer, messages: list[dict], tools: list[dict] | None, max_length: int):
    text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, enable_thinking=False)
    start = text.rfind("<|im_start|>assistant\n")
    if start < 0:
        return None
    start += len("<|im_start|>assistant\n")
    prompt = tokenizer.encode(text[:start], add_special_tokens=False)
    target = tokenizer.encode(text[start:], add_special_tokens=False)
    if not target or len(prompt) + len(target) > max_length:
        return None
    return {"input_ids": prompt + target, "completion_mask": [0] * len(prompt) + [1] * len(target)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    for name in ("model", "study", "replay", "train-split", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--examples", type=int, default=480)
    ap.add_argument("--max-length", type=int, default=4096)
    a = ap.parse_args(argv)

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    train_ids = set(a.train_split.read_text().split())
    if any(row["task_id"] not in train_ids for row in load_rows(a.replay)):
        raise ValueError("The replay archive contains a task outside the frozen training split")

    rng = random.Random(0)
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    replay_examples = []
    for row in replay_rows([str(a.replay)]):
        for window in replay_windows(row["messages"]):
            encoded = encode_example(tokenizer, window, TOOL_SCHEMAS, a.max_length)
            if encoded:
                replay_examples.append(encoded)
    if not replay_examples:
        raise ValueError("No rule-verified tool-use replay examples fit the training context")
    n_replay = round(0.4 * a.examples)
    replay_mix = rng.sample(replay_examples, min(len(replay_examples), n_replay))
    replay_mix += rng.choices(replay_examples, k=n_replay - len(replay_mix))

    study = load_rows(a.study)
    study_mix = []
    for i in rng.sample(range(len(study)), min(len(study), a.examples * 3)):
        encoded = encode_example(tokenizer, study[i]["messages"], None, a.max_length)
        if encoded:
            study_mix.append(encoded)
        if len(study_mix) == a.examples - n_replay:
            break
    if len(study_mix) != a.examples - n_replay:
        raise ValueError("Insufficient saved self-study examples fit the training context")
    mix = study_mix + replay_mix
    rng.shuffle(mix)
    train = Dataset.from_list(mix)
    print(json.dumps({"study_examples": len(study_mix), "replay_examples": len(replay_mix),
                      "unique_replay_windows_available": len(replay_examples)}), flush=True)

    adapter = LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM", bias="none",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    args = SFTConfig(output_dir=str(a.out), num_train_epochs=1, per_device_train_batch_size=1,
                     gradient_accumulation_steps=4, learning_rate=2e-5, lr_scheduler_type="cosine",
                     bf16=True, gradient_checkpointing=True, max_length=a.max_length, completion_only_loss=True,
                     logging_steps=5, save_strategy="no", report_to="none", push_to_hub=False, seed=0)
    trainer = SFTTrainer(model=str(a.model), args=args, train_dataset=train, processing_class=tokenizer,
                         peft_config=adapter)
    trainer.train()
    trainer.save_model(str(a.out / "adapter"))
    model = trainer.accelerator.unwrap_model(trainer.model).merge_and_unload()
    model.save_pretrained(a.out / "merged")
    trainer.processing_class.save_pretrained(a.out / "merged")
    for name in ("preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json"):
        if (a.model / name).is_file():
            copy2(a.model / name, a.out / "merged" / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
