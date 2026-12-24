from engram_repro.eval.metrics import PRICES, cost_perfect_cache, summarize


def test_perfect_cache_cost():
    usage = [{"prompt_tokens": 1000, "completion_tokens": 100}, {"prompt_tokens": 1500, "completion_tokens": 50}]
    p = PRICES["27b"]
    expect = 1000 * p["in"] + 100 * p["out"] + 1100 * p["cache"] + 400 * p["in"] + 50 * p["out"]
    assert abs(cost_perfect_cache(usage, p) - expect) < 1e-12


def test_summarize_points_per_100k(task001):
    ans = "## Qualifying matters\n- 1003-00001 — x — second-request-strategy-memo.docx\n"
    t = {"task_id": "001", "model": "qwen3.5-4b", "answer": ans, "trajectory_tokens": 50_000,
         "usage": [{"prompt_tokens": 49_000, "completion_tokens": 1000}], "finish_reason": "answer"}
    s = summarize([t], {"001": task001})
    # rule-gradable: C-001..C-007 -> passes C-001, C-004, C-007 = 3/7
    assert abs(s["mean_criteria_pass"] - 3 / 7) < 1e-3
    assert abs(s["pts_per_100k"] - 100 * (3 / 7) / 50_000 * 100_000) < 0.05
