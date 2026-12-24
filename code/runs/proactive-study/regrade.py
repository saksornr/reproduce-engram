"""Retry only unparsable judge verdicts with the identical rubric and a longer response cap."""
import json,sys
from pathlib import Path
from openai import OpenAI
from engram_repro.grade.judge import RUBRIC_PROMPT, JUDGE_MODEL,parse_verdict
from evidence import ROOT,OUT
name=sys.argv[1];url=sys.argv[2]
p=ROOT/'runs'/name/'judged'/(name+'.eval.judged.jsonl')
rows=list(map(json.loads,p.open()));assert len(rows)==80
changes=[]
for r in rows:
    failed=[k for k,w in r['judge_reasoning'].items() if w.startswith('unparseable judge output')]
    if not failed:continue
    client=OpenAI(base_url=url,api_key='local',timeout=600)
    task=json.loads((ROOT/'data/tasks'/r['task_id']/'task.json').read_text())
    for c in task['criteria']:
        if c['id'] not in failed:continue
        prompt=RUBRIC_PROMPT.format(task_description=task['title'],agent_output=r['answer'][:60000],criterion_title=c['title'],match_criteria=c['match_criteria'])
        answer=client.chat.completions.create(model=JUDGE_MODEL,messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=3200,extra_body={'reasoning_effort':'none'})
        v,why=parse_verdict(answer.choices[0].message.content)
        if v is None:continue
        changes.append(dict(run=name,task_id=r['task_id'],criterion=c['id'],old=r['judge'][c['id']],new=v))
        r['judge'][c['id']]=v;r['judge_reasoning'][c['id']]=why
if changes:
    tmp=p.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows));tmp.replace(p)
    with (OUT/'judge-parse-retries.jsonl').open('a') as f:
        for r in changes:f.write(json.dumps(r)+'\n')
print(name,'retried',len(changes),flush=True)
