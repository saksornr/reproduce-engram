"""Source selection, supported claim writing, and document-led matter reconsideration."""
import argparse
import collections
import statistics
import time
from config import *
from evidence import excerpt, options, rank_prompt
from sources import Sources,valid
from runner import Calls
from policy import SYSTEM as QUALIFY

PROVE=('Choose the numbered passage that directly proves each finding before writing the finding. '
       'Write up to two concise, distinct, atomic facts that directly answer the request. Preserve actual '
       'names, dates, amounts, legal status and qualifications. Return an empty findings array if the passages lack proof.')
CHECK=('Does the quoted evidence support every factual detail of this claim in this context? Reject an incorrect '
       'matter, amount, date, legal status or proposed event described as completed. Reply Yes or No.')
SYNTH=('Answer the research request using only the numbered findings. Give precise comparisons, counts or dates '
       'when justified. For each short claim choose the supporting numbered findings. Do not claim exhaustiveness '
       'if it cannot be established. Return an empty array if evidence is insufficient.')

def cite(s,name):
    return f"{name} ({s['path']}, lines {s['line']}–{s['end_line']})"

def read_refs(docs,q,legacy=False):
    result=[]
    for d in docs:
        for s in d['spans'][:2]:
            frag=excerpt(s,q,440 if legacy else 420)
            if frag not in [x['span'] for x in result]:
                result.append(dict(name=d['name'],span=frag))
    return result

def mk_context(refs):
    return '\n'.join(f"[{j}] {r['name']} | {r['span']['quote']}" for j,r in enumerate(refs,1))

def qualified(calls,cases):
    jobs=[]
    for c in cases:
        t=c['task'];rs=read_refs(c['ranked'][:3],t['question'])
        c.setdefault('qualification_sources',[]).append(rs)
        body=f"Request: {t['question']}\nInitial qualifying list: {', '.join(t['selected'])}\nCandidate: {c['m']}\nOriginal sources:\n"+mk_context(rs)
        jobs.append((c['a'],template(calls.tok,QUALIFY,body)))
    for c,v in zip(cases,calls.run(jobs,'binary',PARENT,reserve=750)):
        c['qualification_margin']=(v[1]-v[0]) if v else None
        c['keep']=bool(v and v[1]-v[0]>1)

def reviews(calls,cases):
    jobs=[]
    for c in cases:
        t=c['task'];refs=c['refs'];q=t['question']
        c.setdefault('read_paths',[]).extend(r['span']['path'] for r in refs)
        jobs.append((c['a'],template(calls.tok,PROVE,q+'\nMatter '+c['m']+'\n'+mk_context(refs))))
    candidates=[];checks=[]
    for c,answer in zip(cases,calls.run(jobs,'proof',reserve=450)):
        for item in (answer or {}).get('findings',[]):
            j=item.get('source',0);claim=item.get('claim','').strip()
            if not claim or not (1<=j<=len(c['refs'])):continue
            r=c['refs'][j-1]
            if not valid(r['span'],c['m']):raise ValueError('Source coordinate mismatch')
            fact=dict(matter=c['m'],claim=claim,**r)
            if fact in c['facts']:continue
            candidates.append((c,fact));checks.append((c['a'],template(calls.tok,CHECK,
                    'Matter: '+c['m']+'\nClaim: '+claim+'\nSource: '+r['name']+'\n'+r['span']['quote'])))
    for (c,f),v in zip(candidates,calls.run(checks,'binary',reserve=300)):
        if v and v[1]>v[0] and f not in c['facts']:c['facts'].append(f)

def batch(calls,tasks,accounts,mode,adapter,reader=reviews,protect_existing=False):
    cases=[];qjobs=[];late_ranks=[]
    for t,a in zip(tasks,accounts):
        matters=t['selected']+(t['reopen'] if mode in ('rescue','wider') else [])
        for m in matters:
            ms=t['matters'][m]; docs=ms['old'] if mode=='writer' else ms['new']
            case=dict(task=t,a=a,m=m,reopened=m not in t['selected'],keep=m in t['selected'],
                      ranked=docs[:],facts=[],margin=None,qualification_margin=None)
            cases.append(case)
            if mode not in ('writer','oracle'):
                opts=options(docs,t['question'])
                job=(a,rank_prompt(calls.tok,t['question'],opts))
                (late_ranks if protect_existing and case['reopened'] else qjobs).append((case,job))

    def rank(pending):
        if not pending:
            return
        jobs=[job for _,job in pending]
        for (c,_),scores in zip(pending,calls.run(jobs,'rank',adapter,reserve=1400)):
            if scores:
                ds=c['ranked']
                order=sorted(range(len(ds)),key=lambda j: -scores[j])
                c['ranked']=[ds[j] for j in order]
                c['margin']=scores[order[0]]-scores[-1] if order else None

    rank(qjobs)
    if not protect_existing:
        qualified(calls,[c for c in cases if c['reopened']])
    initial=[c for c in cases if c['keep']]
    for c in initial:c['refs']=read_refs(c['ranked'] if mode=='writer' else c['ranked'][:3],c['task']['question'],mode=='writer')
    reader(calls,initial)
    if protect_existing:
        # Reserve part of the remaining allowance for synthesizing verified findings.
        synthesis_budget=[min(1600,a['remaining']//2) for a in accounts]
        for a,reserved in zip(accounts,synthesis_budget):
            a['remaining']-=reserved
        rank(late_ranks)
        reconsider=[c for c in cases if c['reopened'] and c['margin'] is not None]
        qualified(calls,reconsider)
        accepted=[c for c in reconsider if c['keep']]
        for c in accepted:c['refs']=read_refs(c['ranked'][:3],c['task']['question'])
        reader(calls,accepted)
        for a,reserved in zip(accounts,synthesis_budget):
            a['remaining']+=reserved
    if mode=='wider':
        extra=[]
        for t in tasks:
            pool=[c for c in cases if c['task'] is t and (not c['facts'] or (c['margin'] or 0)<1) and len(c['ranked'])>3]
            if pool:
                c=min(pool,key=lambda x:(bool(x['facts']),-float(x['margin'] or 0)))
                c['extra_read']=True
                c['ranked']=c['ranked'][3:6]+c['ranked'][:3]+c['ranked'][6:]
                if c['reopened'] and not c['keep']:qualified(calls,[c])
                if c['keep']:
                    c['refs']=read_refs(c['ranked'][:3],t['question']);extra.append(c)
        reader(calls,extra)
    for c in cases:
        if c['reopened'] and not c['facts']:
            c['keep']=False
    by=collections.defaultdict(list)
    for c in cases:by[c['task']['task_id']].append(c)
    jobs=[];ledgers=[]
    for t,a in zip(tasks,accounts):
        facts=[f for c in by[t['task_id']] if c['keep'] for f in c['facts']]
        ledgers.append(facts)
        body=t['question']+'\n'+'\n'.join(f"[{j}] {f['matter']}: {f['claim']}" for j,f in enumerate(facts,1))
        jobs.append((a,template(calls.tok,SYNTH,body)))
    raw=calls.run(jobs,'memo');checks=[];pending=[];bodies=collections.defaultdict(list)
    for t,a,facts,res in zip(tasks,accounts,ledgers,raw):
        for item in (res or {}).get('answer',[]):
            ids=list(dict.fromkeys(item.get('evidence',[])));claim=item.get('claim','').strip()
            if not ids or not claim or any(j<1 or j>len(facts) for j in ids):continue
            refs=[facts[j-1] for j in ids]
            context='\n'.join(f['matter']+' | '+f['name']+' | '+f['span']['quote'] for f in refs)
            checks.append((a,template(calls.tok,CHECK,'Claim: '+claim+'\nEvidence:\n'+context)))
            pending.append((t['task_id'],claim,refs))
    for (i,claim,refs),v in zip(pending,calls.run(checks,'binary')):
        if v and v[1]>v[0]:bodies[i].append(dict(claim=claim,refs=refs))
    out=[]
    for t,a,facts in zip(tasks,accounts,ledgers):
        i=t['task_id'];chosen=[c for c in by[i] if c['keep']]
        lines=[]
        for c in chosen:
            detail=' '.join(f['claim']+' ['+cite(f['span'],f['name'])+']' for f in c['facts'])
            lines.append('- '+c['m']+' — '+(detail or 'Available evidence did not verify the requested finding.'))
        body=[]
        for b in bodies[i]:
            citations=list(dict.fromkeys(cite(f['span'],f['name']) for f in b['refs']))
            body.append(b['claim']+' ['+'; '.join(citations)+']')
        if not body:body=[f['claim']+' ['+cite(f['span'],f['name'])+']' for f in facts[:4]]
        text='## Qualifying matters\n'+('\n'.join(lines) or 'No matter verified.')+'\n\n## Answer\n'+(' '.join(body) or 'The available sources do not establish an answer.')
        trace={c['m']:dict(ranked=[d['path'] for d in c['ranked']],read=list(dict.fromkeys(c.get('read_paths',[]))),margin=c['margin'],reopened=c['reopened'],qualified=c['keep'],qualification_margin=c['qualification_margin'],qualification_sources=c.get('qualification_sources',[]),extra_read=c.get('extra_read',False),findings=c['facts']) for c in by[i]}
        assert a['remaining']>=0
        out.append(dict(task_id=i,model='citation-'+mode,answer=text,selected=[c['m'] for c in chosen],trace=trace,
                        synthesis=bodies[i],prompt_tokens=a['pt'],completion_tokens=a['ct'],trajectory_tokens=a['pt']+a['ct'],budget_skips=dict(a['skips'])))
    return out

def account(b,mean,mode):
    # Pool 20% of the writer budget so empty historical lists can also recover evidence.
    limit=int(.8*b['residual']+.2*mean)
    if mode=='wider':limit+=int(.25*(limit+b['prompt']+b['completion']))
    return dict(pt=b['prompt'],ct=b['completion'],remaining=limit,skips=collections.Counter())

def main(modes):
    calls=Calls(engine());budgets=load(HERE/'budget.json')
    for mode in modes:
        if mode in ('trained','rescue','wider'):
            while not (HERE/'selection.json').exists():time.sleep(3)
            step=load(HERE/'selection.json')['step'];adapter=MODELS/f'step-{step:02d}'
        else:adapter=PARENT
        for cohort,ids in [('historical',OLD),('fresh',FRESH)]:
            mean=statistics.mean(budgets[i]['residual'] for i in ids)
            for start in range(0,len(ids),10):
                sub=[i for i in ids[start:start+10] if not (HERE/'answers'/mode/(i+'.json')).exists()]
                if not sub:continue
                ts=[load(HERE/'packets'/(i+'.json')) for i in sub]
                for r in batch(calls,ts,[account(budgets[i],mean,mode) for i in sub],mode,adapter):
                    save(HERE/'answers'/mode/(r['task_id']+'.json'),r)
                print(mode,cohort,start+len(sub),flush=True)
            name=f'citation-{mode}-{cohort}'
            write_rows(ROOT/'runs'/name/(name+'.eval.jsonl'),[load(HERE/'answers'/mode/(i+'.json')) for i in ids])
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('modes',nargs='+',choices=ARMS);main(parser.parse_args().modes)

