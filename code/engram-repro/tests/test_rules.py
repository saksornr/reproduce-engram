from engram_repro.grade.rules import asserted_ids, classify, grade, reward

GOOD = """## Qualifying matters
- 1003-00001 — Harrowgate PE drew an HSR second request — Antitrust/second-request-strategy-memo.docx
- 1038-00001 — Cascade Retail second request — Litigation/joint-status-report.docx
- 1041-00001 — Solara Digital second request — Antitrust/substantial-compliance-certification-letter.docx

## Answer
Three matters drew second requests.
"""


def kinds(task):
    return {c["id"]: (classify(c).kind if classify(c) else None) for c in task["criteria"]}


def test_task001_classification(task001):
    k = kinds(task001)
    assert k["C-001"] == k["C-002"] == k["C-003"] == "matter"
    assert k["C-004"] == k["C-005"] == k["C-006"] == "doc"  # "Second-request record" titles
    assert k["C-007"] == "precision"


def test_all_correct(task001):
    g = grade(task001, GOOD)
    assert all(g["verdicts"][f"C-00{i}"] for i in range(1, 8))
    assert abs(reward(task001, GOOD, 0) - 1.0) < 1e-9


def test_id_dump_scores_zero(task001):
    ids = [f"{1000 + i // 7:04d}-{i % 7 + 1:05d}" for i in range(266)] + ["1003-00001", "1038-00001", "1041-00001"]
    dump = "## Qualifying matters\n" + "\n".join(f"- {i}" for i in ids) + "\n"
    assert grade(task001, dump)["dump"]
    assert reward(task001, dump, 0) == 0.0


def test_extra_id_fails_precision(task001):
    ans = GOOD.replace("## Answer", "- 1001-00004 — maybe — x.docx\n\n## Answer")
    g = grade(task001, ans)
    assert g["verdicts"]["C-007"] is False
    assert reward(task001, ans, 0) == 0.0  # gated by precision


def test_whitelisted_extra_is_fine(task001):
    ans = GOOD.replace("## Answer", "- 1003-00003 — also cleared — y.docx\n\n## Answer")
    assert grade(task001, ans)["verdicts"]["C-007"] is True


def test_reasoning_mention_is_not_assertion(task001):
    ans = GOOD.replace("- 1003-00001 — Harrowgate PE drew an HSR second request — Antitrust/second-request-strategy-memo.docx\n", "")
    ans += "\nNote: 1003-00001 was considered but I am unsure.\n"
    g = grade(task001, ans)
    assert "1003-00001" not in asserted_ids(ans)
    assert g["verdicts"]["C-001"] is False


def test_doc_on_matter_line(task001):
    ans = "## Qualifying matters\n- 1003-00001 — second request — hsr-withdrawal-letter.docx\n\n## Answer\n"
    assert grade(task001, ans)["verdicts"]["C-004"] is True
    wrong_line = "## Qualifying matters\n- 1003-00001 — second request\n- 1038-00001 — x — hsr-withdrawal-letter.docx\n"
    assert grade(task001, wrong_line)["verdicts"]["C-004"] is False


def test_no_section_gives_empty_assertions(task001):
    g = grade(task001, "1003-00001 1038-00001 1041-00001")
    assert g["asserted"] == []
    assert g["verdicts"]["C-001"] is False


def test_token_penalty(task001):
    assert abs(reward(task001, GOOD, 50_000, lam=0.1) - 0.95) < 1e-9


def test_empty_answer_earns_nothing(task001):
    assert reward(task001, "## Qualifying matters\n\n## Answer\nNone found.", 0) == 0.0


def test_partial_credit(task001):
    ans = "## Qualifying matters\n- 1003-00001 — x — hsr-withdrawal-letter.docx\n"
    # positives: C-001..C-006 -> C-001 and C-004 pass = 2/6; precision passes
    assert abs(reward(task001, ans, 0) - 2 / 6) < 1e-9


def test_evidence_reward_preserves_partial_credit_and_penalizes_false_positives(task001):
    from engram_repro.env.workspace_env import evidence_reward

    wrong_heading = GOOD.replace("## Answer", "Conclusion")
    unverified_matter = GOOD.replace("## Answer", "- 1001-00004 — unverified\n\n## Answer")
    clean = evidence_reward(task001, GOOD, 0)
    assert clean > evidence_reward(task001, wrong_heading, 0)
    assert clean > evidence_reward(task001, unverified_matter, 0) > evidence_reward(task001, "", 0)
    assert evidence_reward(task001, GOOD, 1000) < clean


def test_search_reward_favors_relevant_hits_over_listing_matters(task001):
    from engram_repro.env.workspace_env import search_reward

    relevant = {"1003-00001", "1038-00001"}
    clean, coverage = search_reward(task001, relevant)
    noisy, _ = search_reward(task001, relevant | {"1111-11111", "2222-22222"})
    missing, _ = search_reward(task001, set())
    assert clean > noisy > 0 > missing
    assert coverage["retrieval_precision"] == 1
