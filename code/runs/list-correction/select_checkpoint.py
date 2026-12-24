"""Select the trained policy with development scores from its deployment backend."""
from vllm.lora.request import LoRARequest

from common import HERE, OUTMODEL, load, new_llm, save
from evaluate import calibrate, wait


def main():
    destination = HERE / "deployment-selection.json"
    if destination.exists():
        return
    llm = new_llm(lora=True)
    tok = llm.get_tokenizer()
    curves = []
    for step in (12, 24, 36, 46):
        folder = OUTMODEL / f"step-{step:02d}"
        wait(folder / "completed.json")
        adapter = LoRARequest(f"list-step-{step}", step, str(folder))
        scores = calibrate(llm, tok, adapter)
        curves.append(dict(step=step, **scores))
        save(HERE / "deployment-curves.json", curves)
        print(f"Development step {step}: list F1 {scores['f1']:.4f}, exact {scores['exact']:.4f}", flush=True)

    wait(HERE / "selection.json")
    wait(HERE / "frozen-threshold.json")
    result = load(HERE / "selection.json")
    if "training_backend_selection" not in result:
        result["training_backend_selection"] = result["selected"]
    result["selected"] = max(curves, key=lambda row: (row["utility"], row["precision"], -row["step"]))
    result["frozen_control"] = load(HERE / "frozen-threshold.json")
    result["backend"] = "vllm"
    save(HERE / "selection.json", result)
    save(destination, result)


if __name__ == "__main__":
    main()
