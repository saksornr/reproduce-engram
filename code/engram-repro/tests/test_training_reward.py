from engram_repro.grade import training


def test_blank_handin_is_worse_than_any_scored_answer(monkeypatch):
    task = {"id": "train", "criteria": [{"id": "a"}, {"id": "b"}]}
    monkeypatch.setattr(training, "_client", lambda url: None)
    def judge(client, task, criterion, answer):
        return "no matching matters" in answer or ("partial" in answer and criterion["id"] == "a"), ""
    monkeypatch.setattr(training, "judge_criterion", judge)
    answers = [" ", "incorrect", "partial", "no matching matters under the stated conditions"]
    scored = training.grade_group("unused", [task] * len(answers), answers)
    assert [reward for reward, _ in scored] == [-1, 0, 0.5, 1.3]
    assert scored[-1][1]["complete_evidence"]
