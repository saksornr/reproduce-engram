"""Write the experiment report after verified, complete scoring."""
import json
import random
import statistics as st
from pathlib import Path
from engram_repro.grade.rules import load_tasks
from engram_repro.tasks.split import components

out=Path(__file__).resolve().parent
root=out.parents[1]
data=json.loads((out/'metrics.json').read_text())
sel=data['selection']
def judged(name):
    rr=[json.loads(l) for l in next((root/'runs'/name/'judged').glob('*.judged.jsonl')).open()]
    return {r['task_id']:r for r in rr}
target=judged(sel['test_run'])
families=[[t for t in group if t in target] for group in components(load_tasks(root/'data/tasks'))]
families=[f for f in families if f]
def vals(r):
    return st.mean(r['judge'].values()),int(all(r['judge'].values()))
def compare(name):
    base=judged(name); assert base.keys()==target.keys()
    deltas={i:tuple(a-b for a,b in zip(vals(target[i]),vals(base[i]))) for i in target}
    clusters=[(len(f),sum(deltas[i][0] for i in f),sum(deltas[i][1] for i in f)) for f in families]
    rand=random.Random(17);samples=[[],[]]
    for _ in range(10000):
        n,a,b=map(sum,zip(*rand.choices(clusters,k=len(clusters))))
        samples[0].append(100*a/n); samples[1].append(100*b/n)
    return dict(mean_pp=st.mean(v[0] for v in deltas.values())*100,
                all_pass_gains=sum(v[1]>0 for v in deltas.values()),all_pass_losses=sum(v[1]<0 for v in deltas.values()),
                intervals_pp=[[round(sorted(s)[249],2),round(sorted(s)[9749],2)] for s in samples])
comp={name:compare(name) for name in ('qwen35-indexed-control','study-notes-control-base-qwen35','study-notes-control-study-med','study-notes-grpo-step-8')}
target=judged('study-midpoint-original-index')
raw_comparison=compare('qwen35-indexed-control')
data['paired_original_index']=raw_comparison
data['paired']=comp
(out/'metrics.json').write_text(json.dumps(data,indent=2)+'\n')
lines=['# Study-Med with full-rubric GRPO and source-linked notes','',
       'This experiment compares eight updates of GRPO, a supervised Study-Med reader, and an equal-weight mixture of that reader with the original instruction model. The models used the same 80 historical test tasks and the local Qwen4-35B-A3B-FP8 judge.','',
       '## Held-out results','','| Model | Mean criteria pass | All-pass | Tokens/query | Points/100k tokens |','|---|---:|---:|---:|---:|']
best=data['scores'][-1]
comparisons=[]
for i in (0,3,4):
    reference=data['scores'][i]
    delta=(best['mean_criteria_all_80']-reference['mean_criteria_all_80'])*100
    full=best['all_pass_tasks']-reference['all_pass_tasks']
    comparisons.append(f"Against {reference['model']}, the selected reader changed mean criteria pass by {delta:+.2f} percentage points and changed the full-pass count by {full:+d}.")
raw=data['original_index_ablation']
comparisons.append(f"With the original index alone the same weights reached {raw['mean_criteria_all_80']:.2%} and {raw['all_pass_tasks']}/80 full passes.")
lines[2:2]=[' '.join(comparisons),'']
for s in data['scores']:
    lines.append(f"| {s['model']} | {s['mean_criteria_all_80']:.2%} | {s['all_pass_tasks']}/80 | {s['tokens_per_query']:,} | {s['pts_per_100k']:.2f} |")
s=data['original_index_ablation']
lines.append(f"| {s['model']} | {s['mean_criteria_all_80']:.2%} | {s['all_pass_tasks']}/80 | {s['tokens_per_query']:,} | {s['pts_per_100k']:.2f} |")
lines+=['','The last row is a follow-up ablation of the already selected weights, using the original index without notes. The checkpoint was fixed before this comparison.','The first three rows use the earlier raw-document index. The four notes runs add source-linked notes made from 266 matter folders. The same 14 raw excerpts, six research turns, answer recovery, and two tools were available in the notes comparisons. Serving context was enlarged to recover long episodes under the existing agent budget.','',
'## Paired differences','','| Comparator | Change in mean | Approx. 95% interval | Full passes gained / lost |','|---|---:|---:|---:|']
for name,s in [*comp.items(),('Original-index ablation vs indexed base Qwen',raw_comparison)]:
    lo,hi=s['intervals_pp'][0];lines.append(f"| {name} | {s['mean_pp']:+.2f} pp | {lo:+.2f} to {hi:+.2f} pp | {s['all_pass_gains']} / {s['all_pass_losses']} |")
lines+=['',f"Percentile intervals use 10,000 paired resamples of the {len(families)} represented task families. Development and historical benchmark reuse, stochastic decoding and judge uncertainty limit generalization.",'','## Training and selection','',
'GRPO trained a rank-16 adapter from Study-Med step 240 on 128 rollouts across 32 sampled prompts from 106 eligible tasks. The local rubric judge scored each nonempty answer. A complete task earned an additional 0.30, and a blank answer earned −1. Steps 2, 4, 6 and 8 were saved. Step 8 had the higher development mean of the two evaluated GRPO checkpoints. Both recorded zero development full passes.','',
'The supervised comparison trained on 26 source-based teacher answers and ten verified-rollout tool calls from training tasks. Its midpoint variant averages every shared model parameter with the original instruction model after applying the reader adapter. It uses a single 4B model at inference. The supervised reader and its midpoint have a separate training lineage from GRPO.','',
'| Development variant | Mean criteria pass | All-pass |','|---|---:|---:|']
for k,(a,m) in sel['development'].items():lines.append(f'| {k} | {m:.2%} | {a}/19 |')
for key in ('repeat_parent','repeat_candidate'):
    a,m=sel[key];lines.append(f'| {key.replace("_"," ")} (second seed) | {m:.2%} | {a}/19 |')
lines+=['',f"The selected candidate was **{sel['candidate']}**. The first development seed determined the choice and a second seed checked it. The choice was recorded before generating its test answers.",'',
'## Diagnostic evidence','',
'The earlier reward selected an inferior full-rubric answer in 13 of 48 training groups. Group winners averaged 22.42% under the judge, compared with 27.89% for the best available judged answers. Both selections had two full passes. Full-rubric training uses the same judge model as evaluation, which can favor its grading preferences.','',
'In a four-task development reading comparison, verified passages increased Study-Med’s mean from 16.67% to 42.50%, with zero full passes. Base Qwen rose from 32.92% to 100% and passed all four. The sample was chosen for identifiable sources and does not establish a population effect.','',
f"The note builder used {data['note_build_tokens']:,} input and output tokens in total, incurred once. Models saw the same notes in matched evaluations. Across development prefetches the expected matter appeared on 56/153 checks with notes and 45/153 without. An expected source file appeared on 6/21 document checks with notes and 2/21 without. These are retrieval checks. The tables above use the final answer verdicts. Two initially truncated judgments were rerun with an increased output cap and the same rubric prompt and judge.",'']
if 'probes' in data:
    lines+=['## Frozen closed-book probes','', 'The following values use the archived probe scoring function.','', '```json',json.dumps(data['probes'],indent=2),'```','']
(out/'experiment-report.md').write_text('\n'.join(lines))
(out/'report.md').write_text('\n'.join(lines)+'\n\n## Previous experiments\n\n'+(root/'runs/grpo-study-med-research/report.md').read_text())
