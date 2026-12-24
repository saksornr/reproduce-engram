"""Join frozen predictions with scores and verify source and split provenance."""
import argparse
from collections import Counter
import time

from config import FRESH, OLD, ROOT, load, rows, save
from engram_repro.grade.rules import asserted_ids, classify
from near_miss_data import DATA, partition
from repair_baseline import ANSWER_HEADER
from sources import Sources, valid


def changes(evaluated, baseline, ids, lib, tasks):
    assert len(evaluated)==len(ids) and {r['task_id'] for r in evaluated}==set(ids)
    prior={r['task_id']:r for r in baseline}
    counts=Counter()
    statuses=Counter()
    for r in evaluated:
        before=prior[r['task_id']]
        added=set(r['added'])
        assert r['selected']==before['selected']+r['added']
        assert len(added)==len(r['added']) and not added.intersection(before['selected'])
        assert set(r['sources'])==added
        assert added<=asserted_ids(r['answer'])
        assert r['answer'].partition(ANSWER_HEADER)[2]==before['answer'].partition(ANSWER_HEADER)[2]
        assert r['trajectory_tokens']==r['prompt_tokens']+r['completion_tokens']
        assert not added or r['answer']!=before['answer']
        counts['answers_changed']+=bool(added)
        counts['added']+=len(added)
        statuses.update(r['verdict_counts'])
        for m,proofs in r['sources'].items():
            assert all(valid(p['span'],m) and lib.docs[p['span']['path']][2]==p['name'] for p in proofs)
            assert all(p['span']['path'] in r['answer'] for p in proofs)
            counts['added_unseen_passage_matter']+=partition(m)=='passage-test'
        keys=[classify(c) for c in tasks[r['task_id']]['criteria']]
        gold=next((set(g.allow) for g in keys if g and g.kind=='precision'),None)
        if gold is not None:
            counts['labeled_correct_additions']+=len(added&gold)
            counts['labeled_extra_additions']+=len(added-gold)
    return dict(counts=counts,verdicts=statuses)


def main(robust=False):
    required=[DATA/n for n in ('selection.json','criteria-stock.json','criteria-trained.json','reworded-test.json')]
    if robust:
        required.extend(DATA/n for n in ('robust-selection.json','criteria-robust.json','robust-reworded-test.json'))
    required.extend(
        ROOT/'runs'/f'near-miss-{model}-{cohort}'/f'near-miss-{model}-{cohort}.eval.jsonl'
        for model in (('stock','trained','robust') if robust else ('stock','trained')) for cohort in ('historical','fresh')
    )
    while not all(p.is_file() for p in required):
        time.sleep(4)
    from report import graded, paired, scores, tasks
    lib=Sources()
    selection=load(DATA/'selection.json')
    stress=load(DATA/'reworded-test.json')
    summary=load(DATA/'data.json')
    calibration={mode:load(DATA/f'criteria-{mode}.json') for mode in ('stock','trained')}
    splits={name:{r['matter'] for r in rows(DATA/(name+'.jsonl'))}
            for name in ('train','development','passage-test')}
    assert not (splits['train']&splits['development'] or splits['train']&splits['passage-test']
                or splits['development']&splits['passage-test'])
    reference=rows(ROOT/'artifacts/ch-runs/final/judged/qwen4-35b-a3b.eval.judged.jsonl')
    assert {r['task_id'] for r in reference}==set(OLD)
    results={}
    for cohort,ids in [('historical',OLD),('fresh',FRESH)]:
        baseline=graded('citation-append-'+cohort)
        stock=graded('near-miss-stock-'+cohort)
        trained=graded('near-miss-trained-'+cohort)
        results[cohort]=dict(baseline=scores(baseline),stock=scores(stock),trained=scores(trained),
                             trained_vs_stock=paired(trained,stock),trained_vs_baseline=paired(trained,baseline),
                             stock_changes=changes(stock,baseline,ids,lib,tasks),
                             trained_changes=changes(trained,baseline,ids,lib,tasks))
        if robust:
            corrected=graded('near-miss-robust-'+cohort)
            results[cohort].update(robust=scores(corrected),robust_vs_baseline=paired(corrected,baseline),
                                   robust_vs_stock=paired(corrected,stock),
                                   robust_changes=changes(corrected,baseline,ids,lib,tasks))
        if cohort=='historical':
            results[cohort]['qwen4']=scores(reference)
    full=dict(data=summary,checkpoint_selection=selection,reworded_passage_test=stress,
              calibration=calibration,cohorts=results)
    if robust:
        reformulated=load(DATA/'robust-reworded-test.json')
        full.update(robust_training=load(DATA/'robust-selection.json'),robust_fresh_passage_test=reformulated)
        calibration['robust']=load(DATA/'criteria-robust.json')
    save(DATA/('robust-metrics.json' if robust else 'metrics.json'),full)
    original=selection['base_passage_test']
    adapted=selection['held_out_passage_test']
    lines=['# Answer-key-free near-miss verification','',
           f"On {adapted['groups']} held-out contrast sets from unseen archive matters, the verifier changed three-way accuracy from {original['accuracy']:.2%} to {adapted['accuracy']:.2%}. The fraction with all three verdicts correct changed from {original['full_triplet']:.2%} to {adapted['full_triplet']:.2%}. The verdicts are supported, contradicted and unknown. Each set holds the claim fixed while changing the evidence.",'',
           f"With rule-rephrased claims from unseen matters, verdict accuracy changed from {stress['stock']['accuracy']:.2%} to {stress['trained']['accuracy']:.2%} across {stress['trained']['groups']} sets. Complete three-verdict sets changed from {stress['stock']['full_triplet']:.2%} to {stress['trained']['full_triplet']:.2%}. Checkpoint selection preceded both passage tests.",'',
           '| Evaluation cohort | System | Document criteria | Mean criteria pass | All-pass | Tokens/query |',
           '|---|---|---:|---:|---:|---:|']
    names=dict(baseline='Prior answer with citation repair',stock='Stock 4B evidence verifier',
               trained='Source-trained 4B evidence verifier',
               robust='4B verifier trained with varied wording',qwen4='Archived Qwen4-35B-A3B')
    for name,group in results.items():
        for mode,display in names.items():
            if mode not in group:continue
            v=group[mode]
            lines.append(f"| {name} | {display} | {v['doc']}/{v['doc_total']} | {v['mean']:.2%} | {v['full']}/{v['n']} | {v['tokens']:,.0f} |")
    lines+=['','## Transfer to the benchmark','']
    for name,group in results.items():
        counts=Counter(group['trained_changes']['counts'])
        diff=group['trained_vs_baseline']; lo,hi=diff['ci95'][0]
        lines.append(f"- {name.capitalize()}. The trained policy changed {counts['answers_changed']} answers. It added {counts['labeled_correct_additions']} correct and {counts['labeled_extra_additions']} extra matters on tasks with explicit sets. Mean changed by {diff['delta'][0]:+.2f} percentage points versus the citation baseline. The paired task-family 95% interval was {lo:+.2f} to {hi:+.2f}.")
        if robust:
            counts=Counter(group['robust_changes']['counts'])
            diff=group['robust_vs_baseline']; lo,hi=diff['ci95'][0]
            lines.append(f"- {name.capitalize()} with varied wording in training. The corrected verifier changed {counts['answers_changed']} answers. It added {counts['labeled_correct_additions']} correct and {counts['labeled_extra_additions']} extra matters on explicit lists. Mean changed by {diff['delta'][0]:+.2f} points with a 95% paired interval of {lo:+.2f} to {hi:+.2f}.")
    if robust:
        lines+=['','## Follow-up after the wording test','',
                f"After observing the original wording failure, the second run mixed original and rephrased training claims and selected checkpoint {full['robust_training']['step']} using the development split alone. A second wording test used {reformulated['trained']['groups']} held-out files excluded from the earlier passage comparisons. Accuracy was {reformulated['stock']['accuracy']:.2%} for stock 4B, {reformulated['earlier']['accuracy']:.2%} for the original adapter, and {reformulated['trained']['accuracy']:.2%} for the corrected adapter. The benchmark rubric remained outside the second training and prediction run."]
    lines+=['','## Data boundaries','',
            f"The run started from the stock Qwen3.5-4B and updated a rank-8 adapter on {selection['training_groups_seen']} contrast sets generated directly from original records. Status, dates, amounts and exclusivity were altered or withheld. The three passage splits contain disjoint matters. Checkpoint {selection['step']} and the serving thresholds were selected on the source-derived development split. The archive is shared with the legal benchmark, whose historical 80 and additional 45 questions were reused from prior evaluations. The new training and verification code accessed no benchmark rubric or answer key. The benchmark scorer read rubrics only after the new predictions had been written.",
            '',
            'The passage test measures controlled edits and withholding. Its supported examples can share wording with the claim, and the unknown examples were constructed by selecting a different excerpt. Benchmark transfer is a separate measure. The two benchmark comparison runs reuse the same earlier 4B answers, question plans and retrieved source windows. A candidate is appended only if the verifier supports each required condition. The citations are exact excerpts and original file paths. Existing prose stays in the answer.',
            '',
            'The contrast-set design follows the same-claim evidence comparison used in VitaminC and the three verdicts used by FEVER. A fixed claim across the set reduces the opportunity to predict verdicts from claim wording alone. [VitaminC](https://aclanthology.org/2021.naacl-main.52/) · [FEVER](https://fever.ai/) · [Annotation Artifacts in Natural Language Inference Data](https://aclanthology.org/N18-2017/)']
    (DATA/('robust-report.md' if robust else 'report.md')).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--robust',action='store_true')
    main(p.parse_args().robust)
