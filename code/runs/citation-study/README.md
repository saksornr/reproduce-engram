# Evidence-first citation study

The study compares a fixed list-correction baseline with a source-first writer, a full-file retriever, and a trained source-selection adapter. The last two primary conditions revisit up to three matters and test one budgeted extra read. The archived 35B rubric judge evaluates the answers, and a separate blind pass checks sampled claims against their exact excerpts.

From the `machine-study` root, run `bash runs/citation-study/reproduce.sh`. The pipeline uses the existing Step 36 benchmark answers and draft packets, verified document cards, original converted corpus, and local models. Set `CITATION_STUDENT_GPU` and `CITATION_JUDGE_GPU` to choose the devices. The judge serves only on the local loopback interface, port 18432. Existing per-task outputs and model calls can be reused.

The source registry preserves original filenames, corpus-relative paths, byte-independent character offsets, and one-based line ranges. The five primary conditions generate 125 answers each. An additional reader proceeds to the benchmark if it passes the five-question development gate. `report.md` and `metrics.json` contain the paired comparisons. The judged output folders and local answer traces hold the underlying evidence and decisions.

To run the provenance tests alone, run `bash runs/citation-study/run.sh test_citations` after building the index. Private publication uses `publish.py` separately with an authenticated Hugging Face session.

## Repair without rewriting the baseline

`bash runs/citation-study/run.sh repair_baseline historical` and `bash runs/citation-study/run.sh repair_baseline fresh` add checked sources to the archived frozen 4B answers. These runs reuse the matter list and final synthesis. Start the local judge described above, then run `bash runs/citation-study/run.sh grade citation-append-historical citation-append-fresh` and `bash runs/citation-study/run.sh repair_report`. The results are saved in `baseline-repair-report.md` and `baseline-repair-metrics.json`.

## Verify mandatory conditions

After the citation repair, run `bash runs/citation-study/run.sh matter_conditions historical` and repeat with `fresh`. The 4B checks each condition against retrieved original records. Run `matter_additions` with the same cohort arguments to reproduce the comparison with additions alone. Use `grade` on the corresponding `citation-conditions-*` and `citation-condition-additions-*` runs, then use `matter_report` for the paired scores. Per-task traces include the planned conditions, passage addresses, evidence checks, and changes to the matter list.

Run `matter_calibrated train` before the calibrated comparison. This chooses the cutoff from existing training questions. Run `matter_calibrated historical` and `matter_calibrated fresh`, then grade both `citation-condition-calibrated-*` runs before generating the paired report.

## Train and test the answer-key-free passage verifier

Run `near_miss_data` with the same entry point to make contrast sets from the corpus, then run `near_miss_train` on a GPU. Run `near_miss_eval historical` and `near_miss_eval fresh` to compare stock and trained 4B verifiers with the existing 4B answers. The stock and trained conditions use source-derived development thresholds and the same retrieved passages.

Run `near_miss_stress` after training to test the frozen checkpoint on reworded claims. With the local judge running, use `grade near-miss-stock-historical near-miss-stock-fresh near-miss-trained-historical near-miss-trained-fresh` after prediction. `near_miss_report` verifies the source addresses, disjoint passage splits and paired scores. The passage report, selection record and metrics are written under `runs/citation-study/near-miss/`.

Use `near_miss_train --robust` for the follow-up that mixes original and reworded training claims. Run `near_miss_stress --robust` and both cohort arguments to `near_miss_eval` with `--robust`. Grade `near-miss-robust-historical` and `near-miss-robust-fresh`, then use `near_miss_report --robust` for the combined report. The second wording test excludes source files from the earlier passage tests.
