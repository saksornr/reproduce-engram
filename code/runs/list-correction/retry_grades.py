"""Retry malformed verdicts with the original rubric and a longer output cap."""
import json,sys
from pathlib import Path
from openai import OpenAI
from engram_repro.grade.judge import RUBRIC_PROMPT,JUDGE_MODEL,parse_verdict,MAX_ANSWER_CHARS
from common import ROOT,HERE,load
p=Path(sys.argv[1]);rs=list(map(json.loads,p.open()));client=OpenAI(base_url=sys.argv[2],api_key='local')
changed=False
for r in rs:
    task=load(ROOT/'data/tasks'/r['task_id']/'task.json')
    for c in task['criteria']:
        k=c['id']
        if not r['judge_reasoning'][k].startswith('unparseable judge output'):continue
        prompt=RUBRIC_PROMPT.format(task_description=task['title'],agent_output=r['answer'][:MAX_ANSWER_CHARS],criterion_title=c['title'],match_criteria=c['match_criteria'])
        res=client.chat.completions.create(model=JUDGE_MODEL,messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=3000,extra_body={'reasoning_effort':'none'})
        verdict,why=parse_verdict(res.choices[0].message.content)
        if verdict is not None:
            r['judge'][k]=verdict;r['judge_reasoning'][k]=why;changed=True
            with (HERE/'grade-retries.jsonl').open('a') as f:f.write(json.dumps(dict(file=p.name,task_id=r['task_id'],criterion=k,verdict=verdict))+'\n')
if changed:
    tmp=p.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r)+'\n' for r in rs));tmp.replace(p)
