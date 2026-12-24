"""Run the original no-tools memory probes on the selected 4B checkpoint."""
import sys

from vllm.lora.request import LoRARequest

from common import HERE, OUTMODEL, STUDY, load, new_llm
from evaluate import wait

sys.path.insert(0, str(STUDY))
from probes import evaluate


if __name__ == "__main__":
    selection_path = HERE / "selection.json"
    wait(HERE / "deployment-selection.json")
    wait(selection_path)
    step = load(selection_path)["selected"]["step"]
    adapter = LoRARequest("list-correction", 1, str(OUTMODEL / f"step-{step:02d}"))
    evaluate(new_llm(lora=True), adapter, dest=HERE / "closed-book.jsonl")
