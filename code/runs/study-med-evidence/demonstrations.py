"""Collect teacher solutions on train-only raw evidence for a supervised comparison."""
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI
from engram_repro.env.evidence import EvidenceIndex, WORD, STOP_WORDS
from engram_repro.env.prompts import SYSTEM_PROMPT, task_user_message

root=Path(__file__).resolve().parents[2]
corpus=Path((root/'runtime/local-corpus.path').read_text().strip())
workspace=corpus/'workspace'
documents={str(p.relative_to(workspace)):p for p in (workspace/'matters').rglob('*.md')}
by_name={}
for key,p in documents.items(): by_name.setdefault(p.stem.lower(),[]).append(key)
train_ids=(root/'runs/grpo-study-med/train.txt').read_text().split()
assert set(train_ids).isdisjoint((root/'engram-repro/splits/eval.txt').read_text().split())
assert set(train_ids).isdisjoint((root/'runs/grpo-study-med/dev.txt').read_text().split())
index=EvidenceIndex(corpus/'evidence.sqlite3')
client=OpenAI(base_url='http://127.0.0.1:18344/v1',api_key='EMPTY',timeout=400)
def run(tid):
    task=json.loads((root/'data/tasks'/tid/'task.json').read_text())
    terms=set(WORD.findall(task['title'].lower()))-STOP_WORDS
    sources={}
    for criterion in task['criteria']:
        criterion_text=criterion['match_criteria']
        matters=set(re.findall(r'\b\d{4}-\d{5}\b',criterion_text))
        for stem in re.findall(r"([\w&()'-]+)\.(?:docx|xlsx|pptx|eml)",criterion_text,re.I):
            for key in by_name.get(stem.lower(),[]):
                if key.split('/')[1] not in matters: continue
                if key in sources: continue
                lines=documents[key].read_text(errors='replace').splitlines()
                prose=[l for l in lines[2:] if len(l)>30]
                related=sorted(prose,key=lambda l:len(terms & set(WORD.findall(l.lower()))),reverse=True)
                sources[key]=' '.join(lines[:7])[:280]+' ... '+' ... '.join(l[:500] for l in related[:2])
    for h in index.hits(task['title'],limit=12):
        sources.setdefault(h.path.removeprefix('/workspace/'),h.excerpt)
    packet=list(sources.items())[:35]
    random.Random(tid).shuffle(packet)
    source_text='\n\n'.join('/workspace/'+k+'\n'+v for k,v in packet)
    messages=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':task_user_message(task)+'\n\nResearch is complete. Answer from the following retrieved source excerpts.\n'+source_text}]
    result=client.chat.completions.create(model='Qwen/Qwen4-35B-A3B-FP8',messages=messages,temperature=0,max_tokens=1800,extra_body={'reasoning_effort':'none'})
    return {'task_id':tid,'messages':messages,'answer':result.choices[0].message.content or ''}
d=root/'runs/study-med-teacher';d.mkdir(exist_ok=True)
p=d/(d.name+'.eval.jsonl')
previous={json.loads(l)['task_id'] for l in p.open()} if p.exists() else set()
with p.open('a',buffering=1) as f, ThreadPoolExecutor(8) as pool:
    for r in pool.map(run,[t for t in train_ids if t not in previous]): f.write(json.dumps(r)+'\n')
