"""Grade original answers with the archived 35B rubric, sharing only identical judgments."""
import copy
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from engram_repro.grade.rules import load_tasks
from engram_repro.grade.judge import judge_transcript,parse_verdict,RUBRIC_PROMPT,MAX_ANSWER_CHARS,JUDGE_MODEL
from config import *

def main(names=None):
    url='http://127.0.0.1:18432/v1'
    client=OpenAI(base_url=url,api_key='local',timeout=600)
    if names and all(name.startswith('near-miss-') for name in names):
        originals=[ROOT/'runs'/name/(name+'.eval.jsonl') for name in names]
        while not all(p.exists() for p in originals):
            time.sleep(4)
    tasks=load_tasks(ROOT/'data/tasks')
    for _ in range(400):
        try:
            client.models.list();break
        except Exception:time.sleep(3)
    def one(row):
        i=row['task_id'];key=hashlib.sha256((i+'\n'+row['answer']).encode()).hexdigest()
        p=HERE/'verdicts'/(key+'.json')
        if p.exists():j=load(p)
        else:
            t=tasks[i];r=judge_transcript(client,t,dict(task_id=i,answer=row['answer']))
            for c in t['criteria']:
                k=c['id']
                if r['judge_reasoning'][k].startswith('unparseable judge output'):
                    prompt=RUBRIC_PROMPT.format(task_description=t['title'],agent_output=r['answer'][:MAX_ANSWER_CHARS],criterion_title=c['title'],match_criteria=c['match_criteria'])
                    for cap in (1800,3200):
                        resp=client.chat.completions.create(model=JUDGE_MODEL,messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=cap,extra_body={'reasoning_effort':'none'})
                        ok,why=parse_verdict(resp.choices[0].message.content)
                        if ok is not None:
                            r['judge'][k]=ok;r['judge_reasoning'][k]=why;break
                    else:raise ValueError(('Unresolved grade',i,k))
            j={k:r[k] for k in ['judge','judge_reasoning','judge_model']};save(p,j)
        return {**row,**j}
    names=names or ['citation-dev-natural','citation-dev-oracle']+[f'citation-{m}-{c}' for m in ARMS for c in ('historical','fresh')]
    while names:
        for n in names[:]:
            folder=ROOT/'runs'/n;src=folder/(n+'.eval.jsonl');dst=folder/'judged'/(n+'.eval.judged.jsonl')
            if not src.exists():continue
            if not dst.exists():
                with ThreadPoolExecutor(64) as pool:result=list(pool.map(one,rows(src)))
                write_rows(dst,result)
            print('verified grades',n,len(rows(dst)),flush=True);names.remove(n)
        if names:time.sleep(5)
if __name__=='__main__':
    import sys
    main(sys.argv[1:])

