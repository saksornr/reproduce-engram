import json
import statistics
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
run=Path(__file__).resolve().parent
dev_ids=set((root/'runs/grpo-study-med/dev.txt').read_text().split())
def score(name):
    rows=[json.loads(l) for l in (root/'runs'/name/'judged'/(name+'.eval.judged.jsonl')).open()]
    assert len(rows)==len(dev_ids) and {r['task_id'] for r in rows}==dev_ids
    return (sum(all(r['judge'].values()) for r in rows),statistics.mean(statistics.mean(r['judge'].values()) for r in rows))
scores={x:score('study-notes-dev-'+x) for x in ('study-med','base-qwen35','step-4','step-8','reader','midpoint')}
p=scores['study-med']
def rank(key):
    a,m=scores[key]
    return (a>p[0] and m>p[1],a>=p[0] and m>=p[1],a,m)
candidate=max(('step-4','step-8','reader','midpoint'),key=rank)
if candidate=='midpoint':
    adapter='base'
elif candidate=='reader':
    adapter=root/'checkpoints/study-med-verified-reader/final'
else:
    adapter=root/'checkpoints/study-med-evidence'/('checkpoint-'+candidate.split('-')[1])
state={'candidate':candidate,'adapter':str(adapter),'base_model':'study-med-midpoint-reader' if candidate=='midpoint' else 'study-med','development':scores,'test_run':'study-notes-selected','label':'Study-Med + '+candidate+' with notes','development_dominance':rank(candidate)[0]}
if len(sys.argv)>1:
    state['repeat_parent']=score('study-notes-repeat-parent')
    state['repeat_candidate']=score('study-notes-repeat-candidate')
    state['consistent_gain']=bool(state['development_dominance'] and all(x>y for x,y in zip(state['repeat_candidate'],state['repeat_parent'])))
    (run/'selection.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state))
else:
    print(adapter)
