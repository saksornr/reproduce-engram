"""Assemble training and calibration slates and verify near-miss negatives with the student."""
import collections
import re
from pathlib import Path
from config import *
from evidence import options, excerpt
from sources import Sources, span
from engram_repro.grade.rules import classify, stem, FILE_RE, MATTER_RE
from engram_repro.tasks.split import components
from engram_repro.grade.rules import load_tasks

def slates(lib,ids):
    if not set(ids)<=set(TRAIN+DEV):raise ValueError('Training and development only')
    index={(m,stem(n)):p for p,(_,m,n) in lib.docs.items()}
    result=[]
    for i in ids:
        task=load(ROOT/'data/tasks'/i/'task.json'); q=request(i)['question']; grouped={}
        for c in task['criteria']:
            r=classify(c)
            if r and r.matter and r.files:
                g=grouped.setdefault(r.matter,[])
                g.append(dict(paths=[index[r.matter,f] for f in r.files],criterion=c['id']))
        for m,g in grouped.items():
            allkeys=list(dict.fromkeys(p for rule in g for p in rule['paths']))
            ds=lib.retrieve(m,q,12); by={d['path']:d for d in ds}
            # Preserve an unlabeled retrieval ranking for development recall.
            requested=lib.retrieve(m,q,len(allkeys),only=allkeys)
            for d in requested:by.setdefault(d['path'],d)
            for sub in range(0,len(allkeys),5):
                pos=allkeys[sub:sub+5]
                pool=pos+[d['path'] for d in ds if d['path'] not in allkeys][:max(3,8-len(pos))]
                pool=sorted(set(pool),key=lambda p:stable(i+m+p))
                opts=options([by[p] for p in pool],q)
                result.append(dict(source=i,matter=m,question=q,options=opts,keys=pos,criteria=g,
                                   retrieved=[d['path'] for d in ds],origin='benchmark'))
    return result

def synthetic(lib):
    out=[]
    for ex in rows(HERE/'exercises.jsonl'):
        q=ex['question']; m=ex['matter']; p=ex['path']; others=lib.retrieve(m,q,6)
        doc=lib.retrieve(m,q,1,only=[p])[0]
        source=lib.card(p); a=source['start']+source['quote'].index(ex['answer'])
        # Show the original wording around the known answer.
        start=max(source['start'],a-55);end=min(source['end'],max(a+len(ex['answer']),start+150))
        doc['spans']=[span(p,start,end)]
        ds=[doc]+[d for d in others if d['path']!=p][:4];ds.sort(key=lambda d:stable(q+d['path']))
        out.append(dict(source='practice-'+str(stable(q+p)),matter=m,question=q,options=options(ds,q),
                        keys=[p],criteria=[],origin='self-study',answer=ex['answer']))
    return out

def build():
    import time
    from vllm import SamplingParams
    while not (HERE/'exercises.jsonl').exists():time.sleep(5)
    lib=Sources();train=slates(lib,TRAIN);dev=slates(lib,DEV)
    syn=synthetic(lib)
    model=engine();tok=model.get_tokenizer()
    from vllm.lora.request import LoRARequest
    adapter=LoRARequest('study-midpoint-step36',1,str(PARENT))
    verify='Does this specific excerpt establish a concrete fact that answers a part of the request for this matter? A topical similarity is insufficient. Answer Yes, No, or Unclear. Use No only for a clear mismatch in subject, event, terms or status.'
    totals=[0,0]
    for group in (train,syn):
        for j in range(0,len(group),64):
            part=group[j:j+64]; prompts=[]
            for t in part:
                for d in t['options']:
                    prompts.append(template(tok,verify,t['question']+'\nRecord: '+d['name']+'\nPassage: '+d['span']['quote'][:155]))
            responses=model.generate(prompts,SamplingParams(temperature=0,max_tokens=4),lora_request=adapter,use_tqdm=False)
            u=usage(responses);totals=[a+b for a,b in zip(totals,u)];stream=iter(responses)
            for t in part:
                t['positive']=[];t['negative']=[]
                for d in t['options']:
                    verdict=next(stream).outputs[0].text.strip().lower();p=d['path']
                    if p in t['keys'] and verdict.startswith('yes'):t['positive'].append(p)
                    elif p not in t['keys'] and verdict.startswith('no'):t['negative'].append(p)
                    elif t['origin']=='self-study' and t['answer'].lower() in d['span']['quote'][:155].lower() and verdict.startswith('yes'):t['positive'].append(p)
            print('verified',part[0]['origin'],j+len(part),flush=True)
    families=components(load_tasks(ROOT/'data/tasks'))
    groups=sorted([sorted(set(f)&set(TRAIN)) for f in families if set(f)&set(TRAIN)],key=lambda g:-sum(t['source'] in g for t in train))
    counts=[0]*3;assignment={}
    for g in groups:
        fold=min(range(3),key=lambda k:counts[k]);counts[fold]+=sum(t['source'] in g for t in train)
        assignment.update(dict.fromkeys(g,fold))
    for t in train:t['fold']=assignment[t['source']]
    for t in syn:t['fold']=-1
    write_rows(HERE/'train.jsonl',train+syn);write_rows(HERE/'dev.jsonl',dev)
    save(HERE/'practice.json',dict(train_slates=len(train),self_slates=len(syn),dev_slates=len(dev),fold_sizes=counts,
            verified_pairs={k:sum(bool(t['positive'] and t['negative']) for t in grp) for k,grp in [('benchmark',train),('self',syn)]},verification_tokens=totals))
if __name__=='__main__':build()

