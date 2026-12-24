"""Score the citation-only repair against the best saved 4B and archived Qwen4."""
import json
import statistics
from collections import Counter

from config import HERE, ROOT, OLD, FRESH, rows, save
from engram_repro.grade.rules import classify, asserted_ids, stem
from repair_baseline import ANSWER_HEADER
from report import graded, paired, scores, tasks
from sources import Sources, valid


def oracle(rows, kinds):
    summaries = []
    for row in rows:
        verdicts = []
        for criterion in tasks[row['task_id']]['criteria']:
            rule = classify(criterion)
            verdicts.append(row['judge'][criterion['id']] or bool(rule and rule.kind in kinds))
        summaries.append((statistics.mean(verdicts),all(verdicts)))
    return dict(mean=statistics.mean(m for m,_ in summaries),full=sum(f for _,f in summaries))


def validate(data, baseline, ids, lib):
    assert len(data) == len(ids) and {r['task_id'] for r in data} == set(ids)
    by_id = {r['task_id']:r for r in baseline}
    diagnostic = Counter()
    for row in data:
        old = by_id[row['task_id']]
        assert row['selected'] == old['selected']
        assert row['answer'].partition(ANSWER_HEADER)[2] == old['answer'].partition(ANSWER_HEADER)[2]
        before, _, _ = old['answer'].partition(ANSWER_HEADER)
        after, _, _ = row['answer'].partition(ANSWER_HEADER)
        assert all(b.startswith(a) for a,b in zip(before.split('\n'),after.split('\n'),strict=True))
        assert row['trajectory_tokens'] == row['prompt_tokens']+row['completion_tokens']
        assert row['trajectory_tokens'] <= old['trajectory_tokens']+max(5000,int(.28*old['trajectory_tokens']))
        for m, additions in row['additions'].items():
            assert m in old['selected']
            for claim in additions:
                s=claim['span']
                assert valid(s,m) and lib.docs[s['path']][2] == claim['name']
                assert claim['statement'] in row['answer'] and s['path'] in row['answer']
                diagnostic['additions'] += 1
        for c in tasks[row['task_id']]['criteria']:
            rule=classify(c)
            if not rule or rule.kind!='doc':continue
            m=rule.matter; keys=set(rule.files)
            diagnostic['staged'] += any(stem(lib.docs[p][2]) in keys for p in row['staged'].get(m,[]))
            diagnostic['added_accepted_file'] += any(stem(x['name']) in keys for x in row['additions'].get(m,[]))
            diagnostic['gained_doc'] += row['judge'][c['id']] and not old['judge'][c['id']]
            diagnostic['lost_doc'] += old['judge'][c['id']] and not row['judge'][c['id']]
    return dict(diagnostic)


def main():
    path = ROOT/'artifacts/ch-runs/final/judged/qwen4-35b-a3b.eval.judged.jsonl'
    reference = rows(path)
    assert {r['task_id'] for r in reference} == set(OLD) and len(reference)==len(OLD)
    qwen = scores(reference)
    lib = Sources()
    result = {}
    for cohort,ids in [('historical',OLD),('fresh',FRESH)]:
        old = graded('list-frozen-'+cohort)
        new = graded('citation-append-'+cohort)
        result[cohort] = dict(baseline=scores(old),repaired=scores(new),paired=paired(new,old),
                              diagnostics=validate(new,old,ids,lib),all_document_pass=oracle(old,{'doc'}))
        if cohort=='historical':
            result[cohort]['qwen4']=qwen
            result[cohort]['paired_with_qwen4']=paired(new,reference)
            result[cohort]['all_document_and_precision_pass']=oracle(old,{'doc','precision'})
    save(HERE/'baseline-repair-metrics.json',result)
    lines=['# Citation repair on the complete 4B answer','',
           '| Cohort | System | Named-document passes | Mean criteria passed | All-pass | Tokens/query |',
           '|---|---|---:|---:|---:|---:|']
    for cohort,group in result.items():
        for name,label in [('baseline','Frozen 4B with second search'),('repaired','4B with appended evidence'),('qwen4','Archived Qwen4-35B-A3B')]:
            if name not in group:continue
            s=group[name]
            lines.append(f"| {cohort} | {label} | {s['doc']}/{s['doc_total']} | {s['mean']:.2%} | {s['full']}/{s['n']} | {s['tokens']:,.0f} |")
    lines.extend(['','## Evidence and remaining limits',''])
    for cohort,group in result.items():
        diag=group['diagnostics']; effect=group['paired']; lo,hi=effect['ci95'][0]
        lines.append(f"- {cohort.capitalize()} mean changed by {effect['delta'][0]:+.2f} percentage points with a paired task-family 95% interval of {lo:+.2f} to {hi:+.2f}. The repair gained {diag.get('gained_doc',0)} and lost {diag.get('lost_doc',0)} document passes. It staged a named file for {diag.get('staged',0)} criteria and appended a named file for {diag.get('added_accepted_file',0)}.")
    hist=result['historical']
    ceiling=hist['all_document_pass']
    both=hist['all_document_and_precision_pass']
    lines.extend(['',
        f"With all historical document criteria set to pass and other baseline verdicts held fixed, the baseline would reach {ceiling['mean']:.2%} and {ceiling['full']}/80 all-pass. Flipping the precision criteria too would yield {both['mean']:.2%} and {both['full']}/80. These calculations alter verdicts only.",
        '',
        'The 4B reopens files using several separate lexical searches, selects up to two source-backed facts per matter, and checks those facts against the passages. The final answer retains the same matter list and synthesis, with evidence appended to the corresponding matter lines. The 35B graded completed answers. Both cohorts reuse the same firm archive and have appeared in earlier experiments. The comparison charges the archived baseline inference plus every repair call.'])
    (HERE/'baseline-repair-report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
