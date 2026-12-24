"""Validate benchmark coverage and compare first attempts with their revisions."""
import json,random,statistics as st
from collections import Counter
from common import HERE,ROOT,OLD,FRESH,TEST,TRAIN,DEV,allowed,file,load,save,set_metrics,training_ids
from engram_repro.grade.rules import asserted_ids,classify,load_tasks
from engram_repro.tasks.split import components
from engram_repro.eval.metrics import PRICES
from engram_repro.study.probes import score as score_probes

tasks=load_tasks(ROOT/'data/tasks')
matter_registry={p.name for p in (ROOT/'data/workspace/matters').iterdir() if p.is_dir()}
families=components(tasks)
modes=['draft','frozen','trained']
cohorts={'historical':OLD,'fresh':FRESH}
def read(mode,cohort):
    n=f'list-{mode}-{cohort}';d=ROOT/'runs'/n/'judged'
    rows=list(map(json.loads,(d/(n+'.eval.judged.jsonl')).open()));ids=cohorts[cohort]
    assert len(rows)==len(ids) and {r['task_id'] for r in rows}==set(ids)
    for r in rows:
        ks={c['id'] for c in tasks[r['task_id']]['criteria']}
        assert ks==set(r['judge'])==set(r['judge_reasoning']) and all(type(x) is bool for x in r['judge'].values())
        assert r['answer'].startswith('## Qualifying matters\n') and '\n## Answer\n' in r['answer']
        assert not any(s.startswith('unparseable judge output') for s in r['judge_reasoning'].values())
        assert r['trajectory_tokens']==r['prompt_tokens']+r['completion_tokens'] and r['trajectory_tokens']>0
    return {r['task_id']:r for r in rows}
def acc(r):return st.mean(r['judge'].values())
def allpass(r):return int(all(r['judge'].values()))
def paired(a,b):
    assert a.keys()==b.keys();delta={i:(100*(acc(a[i])-acc(b[i])),100*(allpass(a[i])-allpass(b[i]))) for i in a}
    cl=[f for group in families if (f:=[i for i in group if i in a])]
    entries=[(len(f),sum(delta[i][0] for i in f),sum(delta[i][1] for i in f)) for f in cl]
    rng=random.Random(79);samps=[[],[]]
    for _ in range(10000):
        n,x,y=map(sum,zip(*rng.choices(entries,k=len(entries))));samps[0].append(x/n);samps[1].append(y/n)
    return dict(mean_pp=st.mean(d[0] for d in delta.values()),all_pp=st.mean(d[1] for d in delta.values()),
        intervals=[[round(sorted(v)[249],2),round(sorted(v)[9749],2)] for v in samps],families=len(cl),
        gained=sum(d[1]>0 for d in delta.values()),lost=sum(d[1]<0 for d in delta.values()))
def stats(rows):
    c=Counter();exact=[]
    for i,r in rows.items():
        c['unparsed']+=sum(s.startswith('unparseable judge output') for s in r['judge_reasoning'].values())
        pred=set(r['selected']);parsed=asserted_ids(r['answer'])
        c['section_mismatch']+=parsed!=pred
        c['registry_mismatch']+=(parsed & matter_registry)!=pred
        g=allowed(i,TEST)
        if g is None:continue
        seen=set(r['candidates']);g=set(g);exact.append(set_metrics(pred,g))
        c.update(dict(gold=len(g),true_ids=len(pred&g),extra_ids=len(pred-g),missed_before_reading=len(g-seen),missed_after_reading=len((g&seen)-pred),exact_sets=int(pred==g),covered=len(g&seen),all_retrieved=int(g<=seen),any_retrieved=int(bool(g&seen))))
    return dict(n=len(rows),mean=st.mean(acc(r) for r in rows.values()),all_pass=sum(allpass(r) for r in rows.values()),
                tokens=st.mean(r['trajectory_tokens'] for r in rows.values()),points_100k=st.mean(1e7*acc(r)/r['trajectory_tokens'] for r in rows.values()),
                usd_proxy=st.mean(r['prompt_tokens']*PRICES['4b']['in']+r['completion_tokens']*PRICES['4b']['out'] for r in rows.values()),
                mean_candidates=st.mean(len(r['candidates']) for r in rows.values()),
                explicit_lists=len(exact),macro_f1=st.mean(r['f1'] for r in exact),**c)
def edits(a,b):
    out=Counter()
    for i,r in a.items():
        gold=allowed(i,TEST)
        if gold is None:continue
        gold=set(gold);old=set(b[i]['selected']);current=set(r['selected']);add=current-old;drop=old-current
        out.update(dict(good_add=len(add&gold),bad_add=len(add-gold),good_remove=len(drop-gold),bad_remove=len(drop&gold)))
    return dict(out)

def rubric_breakdown(rows):
    counts = {}
    for task_id, row in rows.items():
        for criterion in tasks[task_id]['criteria']:
            rule = classify(criterion)
            kind = rule.kind if rule else 'other'
            cell = counts.setdefault(kind, {'passed': 0, 'total': 0})
            cell['passed'] += int(row['judge'][criterion['id']])
            cell['total'] += 1
    return counts

def by_list_supervision(rows):
    groups = {'explicit_list': [], 'other': []}
    for task_id, row in rows.items():
        group = 'explicit_list' if allowed(task_id, TEST) is not None else 'other'
        groups[group].append(row)
    return {
        name: {'n': len(group), 'mean': st.mean(map(acc, group)), 'all_pass': sum(map(allpass, group))}
        for name, group in groups.items() if group
    }
rows={k:{m:read(m,k) for m in modes} for k in cohorts}
metrics={c:{m:stats(rs) for m,rs in group.items()} for c,group in rows.items()}
diffs={c:{key:paired(group[a],group[b]) for key,a,b in [('overall','trained','draft'),('training','trained','frozen'),('search','frozen','draft')]} for c,group in rows.items()}
actions={c:edits(g['trained'],g['draft']) for c,g in rows.items()}
def external(rel):
    p=ROOT/rel;rs=list(map(json.loads,p.open()));assert len(rs)==80 and {r['task_id'] for r in rs}==set(OLD)
    return {r['task_id']:r for r in rs}
references={}
for name,p in [('35B','artifacts/ch-runs/final/judged/qwen4-35b-a3b.eval.judged.jsonl'),('untrained-4B','runs/qwen35-indexed-control/judged/qwen35-indexed-control.eval.judged.jsonl'),('previous-study-cards','runs/proactive-cards/judged/proactive-cards.eval.judged.jsonl')]:
    ref=external(p);references[name]=dict(mean=st.mean(acc(r) for r in ref.values()),all_pass=sum(allpass(r) for r in ref.values()),tokens=st.mean(r['trajectory_tokens'] for r in ref.values()),paired=paired(rows['historical']['trained'],ref),rubric_breakdown=rubric_breakdown(ref))
selection=load(HERE/'selection.json')
train_ids=training_ids();practice=list(map(json.loads,(HERE/'practice.jsonl').open()))
assert len(practice)==2*len(train_ids) and {r['task_id'] for r in practice}==set(train_ids)
assert all(load(file('draft',i))['coached']==(i in TRAIN) for i in train_ids+DEV+TEST)
separate={i for group in families if not (set(group)&set(OLD)) for i in group if i in FRESH}
independent=paired({i:rows['fresh']['trained'][i] for i in separate},{i:rows['fresh']['draft'][i] for i in separate}) if separate else None
step=selection['selected']['step']
commit_log=HERE/'checkpoint-commits.jsonl'
checkpoint=next((r for r in map(json.loads,commit_log.read_text().splitlines()) if r['step']==step),{'step':step}) if commit_log.exists() else {'step':step}
probe_rows=list(map(json.loads,(HERE/'closed-book.jsonl').open()))
probe_inputs=[]
for name in ['probes','fig7']:
    probe_inputs.extend(map(json.loads,(ROOT/'artifacts/ch-runs/agents'/(name+'.jsonl')).open()))
assert [{k:v for k,v in r.items() if k!='response'} for r in probe_rows]==probe_inputs
closed_book=score_probes(probe_rows)
results=dict(cohorts=metrics,paired=diffs,edits=actions,archived=references,selection=selection,
    checkpoint_curves=load(HERE/'deployment-curves.json'),training_backend_curves=load(HERE/'development.json'),
    deployment={m:load(HERE/(m+'-threshold.json')) for m in ['frozen','trained']},fresh_family_disjoint_tasks=len(separate),
    fresh_family_disjoint_comparison=independent,training_task_presentations=len(practice),sampled_lists=len(practice)*24,
    checkpoint=checkpoint,closed_book=closed_book,closed_book_80=score_probes([r for r in probe_rows if r.get('task_id') in OLD]),
    rubric_breakdown={c:{m:rubric_breakdown(rs) for m,rs in group.items()} for c,group in rows.items()},
    by_task_type={c:{m:by_list_supervision(rs) for m,rs in group.items()} for c,group in rows.items()})
save(HERE/'metrics.json',results)
labels={'draft':'First attempt','frozen':'Second search, frozen policy','trained':'Second search, trained list policy'}
lines=['# Teacher-free whole-list correction','',
       f"The revised 4B reached {metrics['historical']['trained']['mean']:.2%} mean criteria pass and {metrics['historical']['trained']['all_pass']}/80 full passes on the historical set. On the additional 45 tasks it reached {metrics['fresh']['trained']['mean']:.2%} and {metrics['fresh']['trained']['all_pass']}/45.",'',
       '| Tasks | System | Mean criteria pass | All-pass | Tokens per task | Points per 100k tokens |','|---|---|---:|---:|---:|---:|']
for c,group in metrics.items():
    for m,r in group.items():lines.append(f"| {c} | {labels[m]} | {r['mean']:.2%} | {r['all_pass']}/{r['n']} | {r['tokens']:,.0f} | {r['points_100k']:.2f} |")
for name,r in references.items():lines.append(f"| historical | Archived {name} | {r['mean']:.2%} | {r['all_pass']}/80 | {r['tokens']:,.0f} | — |")
lines+=['','## Paired results','',
        'The draft and revised systems used the same frozen 4B to write answers from their selected sources. The frozen and trained revisions had the same expanded evidence. The original 35B used a different search interface and inference budget. The judge was Qwen4-35B-A3B-FP8 for all rubric scores.','']
for c in cohorts:
    for key,title in [('overall','Trained revision versus draft'),('training','Trained versus frozen second search')]:
        p=diffs[c][key];lo,hi=p['intervals'][0]
        lines.append(f"- {c.capitalize()}, {title.lower()}. Mean changed by {p['mean_pp']:+.2f} percentage points (paired 95% interval {lo:+.2f} to {hi:+.2f}). Full passes gained {p['gained']}, lost {p['lost']}.")
for name, label in [('35B', 'archived 35B'), ('untrained-4B', 'archived indexed 4B'), ('previous-study-cards', 'previous 4B document-card system')]:
    p=references[name]['paired']; lo,hi=p['intervals'][0]
    lines.append(f"- Historical, trained revision versus {label}. Mean changed by {p['mean_pp']:+.2f} percentage points (paired 95% interval {lo:+.2f} to {hi:+.2f}). Full passes gained {p['gained']}, lost {p['lost']}.")
lines+=['',f"Intervals resample complete task families 10,000 times within each cohort. Of the additional 45 tasks, {len(separate)} belonged to families absent from the historical 80. All evaluation tasks use the same underlying firm corpus, and earlier closed-book probes covered this benchmark. These 45 tasks were reserved from the new training and development procedures. The historical 80 have been used for multiple experiments.",'','## What the second attempt changed','']
for c in cohorts:
    f=metrics[c]['draft'];t=metrics[c]['trained'];e=actions[c]
    lines.append(f"- {c.capitalize()}. Across {t['explicit_lists']} questions with explicit qualifying lists, source coverage rose from {f['covered']}/{t['gold']} to {t['covered']}/{t['gold']}. The revised policy added {e['good_add']} qualifying and {e['bad_add']} extra IDs. It removed {e['good_remove']} extra and {e['bad_remove']} qualifying IDs. Macro list F1 changed from {f['macro_f1']:.2%} to {t['macro_f1']:.2%}. Exact lists changed from {f['exact_sets']} to {t['exact_sets']}.")
lines+=['','Explicit rubric allowlists serve as complete-set practice targets. Some questions accept any qualifying example, so exact list match and the official all-criteria score can differ. Evidence can also establish a matter while leaving other requested facts incomplete. Token totals include the draft decisions, follow-up search planning, revision decisions, source reviews and final writing as applicable. A revised answer reuses the original list decisions and does not need the draft’s final prose.','',
'## Training and selection','',
f"The student proposed its initial list from up to 16 matter records. It generated alternate search terms after inspecting the list. During training only, it also received separate counts of missing and unsupported matters. A second search kept the original candidates and added up to 24. The student learned across two passes over {len(train_ids)} training tasks. A rank-8 LoRA adapter initialized from the earlier teacher-free verifier was updated {selection['steps']} times. Loss combined complete-list F1, sampled rewards for edits and exact matches, and membership supervision. Missing matters outside the candidate pool remained in the reward denominator. The 35B supplied no training signals.",'',
f"Checkpoint {checkpoint['step']} was selected by development list F1 plus 0.35 times exact match. We recalibrated a single inclusion threshold for each policy in the deployed inference backend using the development split. The trained threshold was {results['deployment']['trained']['threshold']}, the frozen threshold {results['deployment']['frozen']['threshold']}. Both were fixed before scoring their evaluation predictions. All 125 assigned IDs had a final answer and a full criterion verdict vector for each condition.",'',
]
if 'commit' in checkpoint:
    lines.append(f"[Selected whole-list adapter](https://huggingface.co/saksornr/Qwen3.5-4B-LawFirm-LoRAs/tree/main/step-{step:02d})")
lines+=['','## Search behavior and inference cost','']
for c in cohorts:
    first,revised=metrics[c]['draft'],metrics[c]['trained']
    lines.append(f"- {c.capitalize()}. The first search retrieved at least one qualifying matter on {first['any_retrieved']}/{first['explicit_lists']} explicit-list tasks and every qualifying matter on {first['all_retrieved']}. The follow-up retrieved at least one on {revised['any_retrieved']} and every qualifying matter on {revised['all_retrieved']}. The average shortlist grew from {first['mean_candidates']:.1f} to {revised['mean_candidates']:.1f} matters. The revised system cost ${revised['usd_proxy']:.4f} per query using the archived report's 4B token-price proxy.")
    lines.append(f"  All {revised['n']} revised answers contained the required headings. Checking IDs against the firm's matter registry found {revised['registry_mismatch']} disagreements between the final section and the selector. The original numeric pattern also picked up unrelated identifiers such as docket or certificate numbers in {revised['section_mismatch']} answers. Official judge scores use the original answer text.")
lines+=['','The shortlist policy has two prescribed search rounds. These measures describe their results. Costs exclude offline study, training and judging.','',
        '## Closed-book recall','',
        f"With notes and search disabled, the selected adapter answered {closed_book['yes_acc']:.2%} of positive and {closed_book['no_acc']:.2%} of negative probes correctly ({closed_book['balanced_acc']:.2%} balanced accuracy). List recall was {closed_book['list_recall']:.2%}. Tool-output exact match was {closed_book['fig7_exact']:.2%} on the frozen Figure 7 probes.",
        '', 'The model reused its own matter summaries and source-linked document cards prepared before the evaluation questions. The hierarchical study strategy was adapted from [Scaling Proactive Compute](https://github.com/ScalingIntelligence/proactive-compute).']
lines+=['', '## Historical rubric detail', '',
        'Each entry counts individual judge verdicts. The headline mean gives each task equal weight.', '',
        '| Criterion type | Trained revision | Archived 35B |',
        '|---|---:|---:|']
candidate=results['rubric_breakdown']['historical']['trained']
target=references['35B']['rubric_breakdown']
for kind,title in [('matter','Identifying a qualifying matter'),('doc','Citing a specified document'),('precision','Avoiding extra matters'),('other','Remaining rubric criteria')]:
    if kind in candidate:
        x=candidate[kind]; y=target[kind]
        lines.append(f"| {title} | {x['passed']}/{x['total']} | {y['passed']}/{y['total']} |")
lines+=['', '## Transfer beyond list-supervised tasks', '',
        '| Cohort | Task type | Tasks | Frozen revision mean | Trained revision mean |',
        '|---|---|---:|---:|---:|']
for c,group in results['by_task_type'].items():
    for key,title in [('explicit_list','Explicit qualifying set'),('other','Other tasks')]:
        x=group['trained'][key];y=group['frozen'][key]
        lines.append(f"| {c} | {title} | {x['n']} | {y['mean']:.2%} | {x['mean']:.2%} |")
(HERE/'summary.txt').write_text('\n'.join(lines[4:13])+'\n\n[Full list-correction experiment](continuation/list-correction/report.md)\n')
p=HERE/'report.md';tmp=p.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p)
