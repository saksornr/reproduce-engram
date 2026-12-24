"""Blind evaluation-only audit of cited passages and individual factual claims."""
import collections
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from config import *
from engram_repro.grade.judge import JUDGE_MODEL

def examples(rs):
    found={}
    for r in rs:
        claims=[(f['claim'],[f]) for c in r['trace'].values() for f in c['findings']]
        claims += [(f['claim'],f['refs']) for f in r['synthesis']]
        for claim,refs in claims:
            evidence=[dict(matter=f['matter'],name=f['name'],quote=f['span']['quote']) for f in refs]
            key=hashlib.sha256(json.dumps([r['task_id'],claim,evidence],sort_keys=True).encode()).hexdigest()
            found[key]=dict(key=key,task=r['task_id'],claim=claim,evidence=evidence)
    return sorted(found.values(),key=lambda a:a['key'])[:50],len(found)

def main(arms=None):
    client=OpenAI(base_url='http://127.0.0.1:18432/v1',api_key='local',timeout=600)
    def one(item):
        p=HERE/'audit-cache'/(item['key']+'.json')
        if not p.exists():
            prompt=('Independently audit this claim and the quoted records. Decide whether the provided excerpts together support every material factual detail (entity, date, amount, status, scope), and whether each cited record contributes evidence. A related filename or a goal written as a completed event is insufficient. Respond in JSON with boolean fields "supported" and "all_relevant".\nClaim: '+item['claim']+'\nEvidence: '+json.dumps(item['evidence'],ensure_ascii=False))
            for cap in (128,512,1200):
                res=client.chat.completions.create(model=JUDGE_MODEL,messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=cap,extra_body={'reasoning_effort':'none'})
                raw=res.choices[0].message.content or ''
                try:
                    parsed=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
                    if not all(type(parsed[k])==bool for k in ('supported','all_relevant')):continue
                    save(p,{k:parsed[k] for k in ('supported','all_relevant')});break
                except (ValueError,KeyError):continue
            else:raise ValueError(item['key'])
        return dict(key=item['key'],task=item['task'],**load(p))
    pending=[(a,c) for a in (arms or ARMS) for c in ('historical','fresh')]
    while pending:
        for arm,cohort in pending[:]:
            n=f'citation-{arm}-{cohort}';src=ROOT/'runs'/n/(n+'.eval.jsonl')
            if not src.exists():continue
            dest=HERE/'audits'/(n+'.json')
            if not dest.exists():
                sample,total=examples(rows(src))
                with ThreadPoolExecutor(36) as pool:ratings=list(pool.map(one,sample))
                save(dest,dict(total=total,sampled=len(ratings),ratings=ratings))
            pending.remove((arm,cohort));print('audited',n,flush=True)
        if pending:time.sleep(5)
if __name__=='__main__':
    import sys
    main(sys.argv[1:])

