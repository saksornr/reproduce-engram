"""Separate retrieval inputs from the training-only rule labels."""
import argparse
import hashlib
import json
import random
import re
import time
from evidence import query, Library, OUT, ROOT, WORK, SYSTEM, STOP_WORDS, WORD
from engram_repro.grade.rules import classify

def ids(split):
    path=ROOT/('engram-repro/splits/eval.txt' if split=='eval' else f'runs/grpo-study-med/{split}.txt')
    return path.read_text().split()[:80 if split=='eval' else None]

def retrieval(split, notes):
    lib=Library(with_notes=notes); name=split+('' if notes else '-raw')
    dest=OUT/'packets'/name; dest.mkdir(parents=True,exist_ok=True)
    for tid in ids(split):
        part=dest/(tid+'.json')
        if part.exists(): continue
        task=json.loads((ROOT/'data/tasks'/tid/'task.json').read_text())
        title=task['title']; question=task['instructions'].split('\n\nOutput:')[0].strip()
        matters=lib.shortlist(title,question,limit=12,notes=notes)
        group=[]
        for m in matters:
            prompt,docs=lib.packet(title,question,m,notes)
            group.append(dict(matter=m,prompt=prompt,docs=docs))
        part.with_suffix('.tmp').write_text(json.dumps(dict(task_id=tid,question=question,candidates=group))); part.with_suffix('.tmp').replace(part)
        print('prepared',name,tid,flush=True)

def words(text): return [s for s in WORD.findall(text.lower()) if len(s)>2 and s not in STOP_WORDS]

def quizzes(lib,rng):
    examples=[]
    for m,page in sorted(lib.notes.items()):
        # The student writes prose even when asked for numbered links. Anchor short
        # self-written claims by recovering a raw passage and requiring a verbatim span.
        lines=re.split(r'(?<=[.!?])\s+|;\s+|,\s+(?:with|including|resulting in|and)\s+',page['note'])
        fragments=[]
        for line in lines:
            tokens=line.strip(' -*|').split()
            if len(tokens)>32:
                fragments.extend(' '.join(tokens[i:i+22]) for i in range(0,len(tokens)-7,16))
            else: fragments.append(line)
        rng.shuffle(fragments)
        for claim in fragments:
            terms=set(words(claim)); mid='m'+m.replace('-','')
            if len(terms)<5:continue
            matches=lib.db.execute('SELECT path,text FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,0,0,1) LIMIT 12',(f'mid:{mid} AND ('+query(claim)+')',)).fetchall()
            ct=WORD.findall(claim.lower()); candidates=[]
            for path,txt in matches:
                pt=' '+' '.join(WORD.findall(txt.lower()))+' '
                aligned=any(' '+' '.join(ct[i:i+5])+' ' in pt and len(set(ct[i:i+5])-STOP_WORDS)>=3 for i in range(len(ct)-4))
                cov=len(terms&set(words(txt)))/len(terms)
                if aligned and cov>=.55:candidates.append((cov,path,txt))
            if not candidates:continue
            _,source,proof=max(candidates)
            foil=None
            for fp in rng.sample(page['paths'],min(10,len(page['paths']))):
                if fp==source:continue
                for p in (WORK/fp).read_text(errors='replace').splitlines()[2:]:
                    if 160<len(p)<1200 and len(terms & set(words(p)))<=1:
                        foil=(fp,p); break
                if foil:break
            if not foil:continue
            for yes,items in [(True,[(source,proof),foil]),(False,[foil])]:
                rng.shuffle(items)
                docs=dict(items)
                prompt=[dict(role='system',content=SYSTEM),dict(role='user',content='Does this packet provide evidence for your study note? '+claim+'\n\n'+'\n'.join(f'[{i}] {p} | {s}' for i,(p,s) in enumerate(items,1)))]
                examples.append(dict(prompt=prompt,target=yes,source=[list(docs).index(source)+1] if yes else [],passages=list(docs.values()),origin='self-quiz',key=m))
            break
    return examples

def train_data():
    lib=Library(); rng=random.Random(23); rows=[]
    for tid in ids('train'):
        task=json.loads((ROOT/'data/tasks'/tid/'task.json').read_text()); rules=list(filter(None,map(classify,task['criteria'])))
        allow=next((r.allow for r in rules if r.kind=='precision'),None)
        if not allow:continue
        q=task['instructions'].split('\n\nOutput:')[0].strip()
        # Use a real same-topic distractor retrieved from the source corpus. Labels are training-only.
        peers=[m for m in lib.shortlist(task['title'],q,limit=6) if m not in allow]
        for m in sorted(allow)[:3]+peers[:max(1,min(3,len(allow)))]:
            prompt,docs=lib.packet(task['title'],q,m,True)
            matches=[i for i,p in enumerate(docs,1) if any(r.matter==m and any('/'+f+'.md' in p.lower() for f in r.files) for r in rules)]
            rows.append(dict(prompt=prompt,target=m in allow,source=matches,passages=list(docs.values()),origin='train-request',key=tid))
    own=quizzes(lib,rng); rng.shuffle(own)
    # Keep positive and withheld-source versions together in the archive, sample both in training.
    (OUT/'self-quizzes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in own))
    rows+=own[:len(rows)//2]; rng.shuffle(rows)
    if len(rows)<40 or len(own)<20:raise ValueError((len(rows),len(own)))
    path=OUT/'training.jsonl'; tmp=path.with_suffix('.tmp'); tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows));tmp.replace(path)
    print('training examples',len(rows),'available self-quizzes',len(own),flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':train_data()
    else:retrieval(sys.argv[1], '--raw' not in sys.argv)
