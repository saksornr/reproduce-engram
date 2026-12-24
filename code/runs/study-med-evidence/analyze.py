import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
def judged(name):
    p=root/'runs'/name/'judged'/(name+'.eval.judged.jsonl')
    if not p.exists(): return []
    rows=[json.loads(l) for l in p.open()]
    for r in rows:
        assert r['judge'] and all(isinstance(v,bool) for v in r['judge'].values())
    return rows
def metrics(rows):
    return dict(n=len(rows),mean=statistics.mean(statistics.mean(r['judge'].values()) for r in rows),
                all_pass=sum(all(r['judge'].values()) for r in rows),
                parse_failures=sum(w.startswith('unparseable judge output') for r in rows for w in r['judge_reasoning'].values()))
audit=judged('study-med-ranking-audit')
if audit:
    assert len(audit)==192
    old=[];best=[];rank_lost=0;ties=0
    for start in range(0,len(audit),4):
        group=audit[start:start+4]; assert len({r['task_id'] for r in group})==1
        old.append(max(group,key=lambda r:r['reward']))
        target=lambda r:(all(r['judge'].values()),statistics.mean(r['judge'].values()))
        best.append(max(group,key=target))
        rank_lost+=target(old[-1])<target(best[-1])
        ties+=len({target(r) for r in group})==1
    summary=dict(rollouts=metrics(audit),historical_reward_winners=metrics(old),best_judged_in_group=metrics(best),groups_with_same_full_rubric_score=ties,groups_with_strictly_worse_old_winner=rank_lost)
    (out/'reward-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
diagnostic={}
for model in ('study-med','base-qwen35'):
    rows=judged('evidence-diagnostic-'+model)
    if rows:
        assert len(rows)==12
        diagnostic[model]={key:metrics([r for r in rows if r['condition']==key]) for key in ('retrieved','verified','mixed')}
if diagnostic:
    (out/'reader-diagnostic.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    print(json.dumps(diagnostic))
