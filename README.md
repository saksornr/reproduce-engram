# Reproducing Engram with a 4B model

**[Read the post](https://saksornr.github.io/reproduce-engram/)** (interactive charts)

Engram trained a 27B model to "study" a law firm's files ([post 1](https://engram.com/blog/legal-agents-with-memory)) and to use notes better with GRPO ([post 2](https://engram.com/blog/learning-in-a-world-of-notes)). I tried the same ideas with Qwen3.5-4B on the same synthetic firm. This is an independent, small-scale attempt. Engram did not publish code.

![Scores for each system, compared with the untrained 4B and 35B](figures/all_runs.png)

| Claim | My result (80 tasks) | Verdict |
|---|---|---|
| Study puts knowledge in the weights | "Yes" recall 8.4% → 27.2%, balanced accuracy 46.6% → 41.8% | Not shown |
| Study makes a better agent | 32.1% → 26.2% of criteria passed | Not reproduced |
| Study makes queries cheaper | 33.1k → 10.0k tokens, with a lower score | Partly |
| Notes help the untrained model | 32.1% → 31.0% | Not reproduced |
| GRPO helps a model use notes | 21.2% → 21.6% | No clear gain |

My best system reached 44.8% with averaged weights, a second search and citation repair. It also reads notes the 4B wrote. An untrained 35B scored 61.6%. I never ran the untrained 4B through that final pipeline, so I can't say how much of the gain comes from training.

## Weights

- [Study-Med](https://huggingface.co/saksornr/Qwen3.5-4B-LawFirm-Study-240steps) (240 steps) and [Study-High](https://huggingface.co/saksornr/Qwen3.5-4B-LawFirm-Study-360steps) (360 steps)
- [Merged 4B](https://huggingface.co/saksornr/Qwen3.5-4B-LawFirm-Study-Merged), used by the best systems
- [Adapters](https://huggingface.co/saksornr/Qwen3.5-4B-LawFirm-LoRAs): GRPO runs, matter picker, verifiers

## What's here

- `docs/`: the post
- `results/`: scores for every run and task, paired intervals, closed-book breakdown
- `analysis/`: scripts that build `results/`, the charts and the page data
- `code/engram-repro/`: study data, fine-tuning, GRPO, agent, graders and tests
- `code/runs/`: the later experiments (notes, wiki, second search, citations, verifiers)

## Rebuild the charts

```bash
pip install matplotlib
python analysis/make_charts.py      # static images
python analysis/build_page_data.py  # data for the post
python -m http.server -d docs       # preview at localhost:8000
```

`analysis/build_results.py` rebuilds `results/` from raw judged transcripts, which are not in this repo.

## Rerun the experiments

The firm's files and tasks come from [harveyai/harvey-labs](https://github.com/harveyai/harvey-labs), under `tasks/firm-knowledge`. They are not copied here.

```bash
cd code/engram-repro
uv sync
export CH_TASKS=/path/to/harvey-labs/tasks/firm-knowledge/tasks
uv run pytest
```

Then, in order: `corpus/convert.py` (files to markdown), `study/selfstudy.py` (write study questions), `study/sft.py` (fine-tune), `rl/train_grpo.py` (GRPO), `eval/run_eval.py` and `grade/judge.py` (score). Configs are in `configs/`.

The scripts in `code/runs/` are the ones I ran, lightly cleaned. They expect `checkpoints/`, `data/` and a Python environment at `runtime/venv` inside `code/`, and they build on each other's outputs, so expect to adjust paths. I have not tested a full rerun from a fresh clone.
