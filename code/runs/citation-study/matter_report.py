"""Check provenance and compare the condition verifier with both 4B baselines."""
from collections import Counter

from config import FRESH, HERE, OLD, ROOT, load, rows, save
from engram_repro.grade.rules import asserted_ids, classify
from report import graded, paired, scores, tasks
from sources import Sources, valid


def diagnostics(results, baseline, ids, lib, max_extra=27000):
    assert len(results)==len(ids) and {r['task_id'] for r in results}==set(ids)
    control={r['task_id']:r for r in baseline}
    counts=Counter()
    modes=Counter()
    registry=set(lib.by_matter)
    for r in results:
        old=control[r['task_id']]
        before,after=set(old['selected']),set(r['selected'])
        adds,removes=set(r['added']),set(r['removed'])
        assert adds==after-before and removes==before-after
        assert r['trajectory_tokens']==r['prompt_tokens']+r['completion_tokens']
        assert 0<=r['trajectory_tokens']-old['trajectory_tokens']<=max_extra
        assert bool(adds or removes) or r['answer']==old['answer']
        assert after<=asserted_ids(r['answer'])&registry
        modes[r['plan']['mode'] if r['plan'] else 'preserve']+=1
        counts['cross_references_to_removed']+=len(removes&asserted_ids(r['answer']))
        counts['tasks_changed']+=bool(adds or removes)
        counts['added']+=len(adds)
        counts['removed']+=len(removes)
        cases=r['trace']
        counts['reconsidered']+=len(set(cases)-before)
        counts['reconsidered_with_decision']+=sum(
            c['decision'] is not None for m,c in cases.items() if m not in before)
        for m in adds|removes:
            check=cases[m]['check']
            assert cases[m]['approved']
            assert all(valid(ref['span'],m) for ref in check['refs'])
            if m in adds:
                assert all(ref['span']['path'] in r['answer'] for ref in check['refs'])
        rules=[(c,classify(c)) for c in tasks[r['task_id']]['criteria']]
        gold=next((set(k.allow) for _,k in rules if k and k.kind=='precision'),None)
        if gold is not None:
            counts['keyed_lists']+=1
            counts['exact_before']+=before==gold
            counts['exact_after']+=after==gold
            counts['correct_additions']+=len(adds&gold)
            counts['incorrect_additions']+=len(adds-gold)
            counts['correct_removals']+=len(removes-gold)
            counts['incorrect_removals']+=len(removes&gold)
            counts['true_before']+=len(before&gold)
            counts['true_after']+=len(after&gold)
            counts['extra_before']+=len(before-gold)
            counts['extra_after']+=len(after-gold)
            counts['required']+=len(gold)
        for c,k in rules:
            if k and k.kind=='precision':
                counts['precision_criteria']+=1
                counts['precision_before']+=old['judge'][c['id']]
                counts['precision_after']+=r['judge'][c['id']]
            if k and k.kind=='doc':
                counts['named_matter_before']+=k.matter in before
                counts['named_matter_after']+=k.matter in after
    return dict(edits=dict(counts),question_modes=dict(modes))


def main():
    lib=Sources()
    output={}
    qwen=rows(ROOT/'artifacts/ch-runs/final/judged/qwen4-35b-a3b.eval.judged.jsonl')
    assert {r['task_id'] for r in qwen}==set(OLD)
    for cohort,ids in [('historical',OLD),('fresh',FRESH)]:
        result=graded('citation-conditions-'+cohort)
        additions=graded('citation-condition-additions-'+cohort)
        calibrated=graded('citation-condition-calibrated-'+cohort)
        prior=graded('citation-append-'+cohort)
        first=graded('list-frozen-'+cohort)
        output[cohort]=dict(conditions=scores(result),additions=scores(additions),calibrated=scores(calibrated),repair=scores(prior),
                            frozen=scores(first),paired=paired(result,prior),
                            paired_additions=paired(additions,prior),
                            paired_calibrated=paired(calibrated,prior),
                            calibrated_diagnostics=diagnostics(calibrated,prior,ids,lib,max_extra=37000),
                            addition_diagnostics=diagnostics(additions,prior,ids,lib),
                            **diagnostics(result,prior,ids,lib))
        if cohort=='historical':
            output[cohort]['qwen4']=scores(qwen)
            output[cohort]['paired_qwen4']=paired(result,qwen)
    calibration=load(HERE/'matter-calibration.json')
    save(HERE/'condition-metrics.json',dict(cohorts=output,calibration=calibration))
    lines=['# Verifying matter conditions against original records','',
           '| Cohort | System | Named-document passes | Mean criteria pass | All-pass | Tokens/query |',
           '|---|---|---:|---:|---:|---:|']
    titles=dict(frozen='Frozen 4B with second search',repair='4B with verified citations added',
                conditions='4B with condition-specific verification',
                additions='Verified additions with prior synthesis',
                calibrated='Training-calibrated verification with prior synthesis',
                qwen4='Archived Qwen4-35B-A3B')
    for cohort,g in output.items():
        for k,label in titles.items():
            if k not in g:continue
            s=g[k]
            lines.append(f"| {cohort} | {label} | {s['doc']}/{s['doc_total']} | {s['mean']:.2%} | {s['full']}/{s['n']} | {s['tokens']:,.0f} |")
    lines+=['','## Matter changes','']
    for cohort,g in output.items():
        d=Counter(g['edits']);effect=g['paired'];lo,hi=effect['ci95'][0]
        lines.append(f"- {cohort.capitalize()}. The verifier changed {d['tasks_changed']} answers, added {d['added']} matters, and removed {d['removed']}. On tasks with explicit qualifying sets it added {d['correct_additions']} correct and {d['incorrect_additions']} extra matters and removed {d['correct_removals']} extra and {d['incorrect_removals']} correct matters. The named-document matters represented in the lists changed from {d['named_matter_before']} to {d['named_matter_after']}. Mean changed by {effect['delta'][0]:+.2f} percentage points versus the citation repair with a paired task-family 95% interval of {lo:+.2f} to {hi:+.2f}.")
        add=Counter(g['addition_diagnostics']['edits']);effect=g['paired_additions'];lo,hi=effect['ci95'][0]
        lines.append(f"- {cohort.capitalize()} with additions alone. The verifier added {add['added']} matters in {add['tasks_changed']} answers. On explicit lists the additions contained {add['correct_additions']} correct and {add['incorrect_additions']} extra matters. Mean changed by {effect['delta'][0]:+.2f} percentage points with a paired task-family 95% interval of {lo:+.2f} to {hi:+.2f}.")
        add=Counter(g['calibrated_diagnostics']['edits']);effect=g['paired_calibrated'];lo,hi=effect['ci95'][0]
        lines.append(f"- {cohort.capitalize()} with training calibration. The verifier added {add['added']} matters in {add['tasks_changed']} answers. On explicit lists the additions contained {add['correct_additions']} correct and {add['incorrect_additions']} extra matters. Mean changed by {effect['delta'][0]:+.2f} percentage points with a paired task-family 95% interval of {lo:+.2f} to {hi:+.2f}.")
    lines+=['','The 4B decomposes the original request, searches the source archive separately for each condition, and checks evidence again before editing the list. Each added matter has original-file references. Removing a matter requires a passage that directly contradicts a mandatory condition. Analysis questions retain the original answer. Both cohorts share the archive and have appeared in previous experiments. The 35B scored finished answers.',
            '',
            f"Calibration used {calibration['examples']} candidate reviews from training tasks alone. The fixed threshold was {calibration['cutoff']}, selecting {calibration['correct']}/{calibration['selected']} labeled positives across {calibration['tasks']} training tasks. Evaluation questions and judgments did not set the cutoff.",
            '',
            'Decomposed Prompting motivates the separate subproblems. IRCoT motivates condition-specific retrieval. The Alignment Bottleneck study motivates retaining the original question in the final evidence check. [Decomposed Prompting](https://arxiv.org/abs/2210.02406) · [IRCoT](https://aclanthology.org/2023.acl-long.557/) · [The Alignment Bottleneck](https://ijcai.org/proceedings/2026/608)']
    (HERE/'condition-report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
