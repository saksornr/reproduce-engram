"""Rerun only truncated verdicts with an increased output cap, preserving an audit trail."""
import json
from pathlib import Path
from openai import OpenAI
from engram_repro.grade.judge import RUBRIC_PROMPT,JUDGE_MODEL,MAX_ANSWER_CHARS,parse_verdict
root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
client=OpenAI(base_url='http://127.0.0.1:18344/v1',api_key='EMPTY',timeout=600)
for name in ('study-notes-selected','study-midpoint-original-index'):
    p=next((root/'runs'/name/'judged').glob('*.jsonl'))
    rows=[json.loads(l) for l in p.open()]
    changed=False
    for r in rows:
        for k,why in list(r['judge_reasoning'].items()):
            if not why.startswith('unparseable judge output:'): continue
            task=json.loads((root/'data/tasks'/r['task_id']/'task.json').read_text())
            c=next(x for x in task['criteria'] if x['id']==k)
            prompt=RUBRIC_PROMPT.format(task_description=task['title'],agent_output=r['answer'][:MAX_ANSWER_CHARS] or '(empty)',criterion_title=c['title'],match_criteria=c['match_criteria'])
            resp=client.chat.completions.create(model=JUDGE_MODEL,messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=3200,extra_body={'reasoning_effort':'none'})
            verdict,reason=parse_verdict(resp.choices[0].message.content)
            if verdict is None: raise ValueError((name,r['task_id'],k))
            r['judge'][k]=verdict;r['judge_reasoning'][k]=reason;changed=True
            with (out/'grading-retries.jsonl').open('a') as log: log.write(json.dumps(dict(run=name,task_id=r['task_id'],criterion=k,previous=why,verdict=verdict,max_tokens=3200))+'\n')
    if changed:
        tmp=p.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        tmp.replace(p)
