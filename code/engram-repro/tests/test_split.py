from pathlib import Path

from engram_repro.grade.rules import load_tasks
from engram_repro.tasks.split import components, split


def test_split_disjoint_components_and_balanced(tasks_dir):
    tasks = load_tasks(tasks_dir)
    train, evl, comps = split(tasks, 0)
    assert len(train) + len(evl) == 250 and not set(train) & set(evl)
    assert abs(len(train) - 125) <= 10
    side = {t: "train" for t in train} | {t: "eval" for t in evl}
    for c in comps:
        assert len({side[t] for t in c}) == 1


def test_committed_split_matches_code(tasks_dir):
    tasks = load_tasks(tasks_dir)
    train, evl, _ = split(tasks, 0)
    assert Path("splits/train.txt").read_text().split() == train
    assert Path("splits/eval.txt").read_text().split() == evl
