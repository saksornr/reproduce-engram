"""Learn an evidence-verification cutoff from training keys, then test it on new questions."""
import argparse
from collections import Counter
import re
import time

from common import allowed, training_ids
from config import FRESH, HERE, OLD, PARENT, ROOT, TRAIN, engine, file, load, request, rows, save, template, write_rows
from matter_conditions import decode_plan, evidence, register, search_queries, shortlist, PLANNER
from repair_baseline import ANSWER_HEADER
from runner import Calls
from solve import cite
from sources import Sources


CHECK = (
    'Does the supplied original evidence establish every requested qualifying condition for '
    'this one candidate? Consider scope, execution, status, timing, and exceptions. An example of '
    'the general topic or a proposed event is insufficient. Answer Yes or No.'
)


def scoring_prompt(tok, task, matter, plan, refs):
    tests='\n'.join(c['requirement'] for c in plan['conditions'])
    documents='\n'.join(f"{r['name']} | {r['span']['quote']}" for r in refs)
    return template(tok,CHECK,f"Request: {task['question']}\nCandidate: {matter}\n"
                    f"Necessary conditions:\n{tests}\nOriginal sources:\n{documents}")


def account(tokens=30000):
    return dict(pt=0,ct=0,remaining=tokens,skips=Counter())


def logit(calls, jobs):
    scores=calls.run(jobs,'binary',PARENT)
    return [v[1]-v[0] if v else None for v in scores]


def learn_cutoff(examples, target=.78):
    for cutoff in sorted({r['margin'] for r in examples}):
        selected=[r for r in examples if r['margin']>=cutoff]
        correct=sum(r['qualifies'] for r in selected)
        if len(selected)>=10 and len({r['task'] for r in selected})>=8 and correct/len(selected)>=target:
            return dict(cutoff=cutoff,selected=len(selected),correct=correct,tasks=len({r['task'] for r in selected}))
    return dict(cutoff=None,selected=0,correct=0,tasks=0)


def calibrate(calls,lib):
    output=HERE/'matter-calibration.json'
    if output.exists():
        return load(output)
    examples=[]
    ids=training_ids()
    assert set(ids)<=set(TRAIN)
    for cursor in range(0,len(ids),8):
        batch=[(i,request(i),account()) for i in ids[cursor:cursor+8]]
        plans=calls.run([(a,template(calls.tok,PLANNER,t['title']+'\n'+t['question']))
                         for _,t,a in batch],'condition_plan')
        jobs=[];labels=[]
        for (i,t,a),raw in zip(batch,plans):
            plan=decode_plan(raw)
            if plan is None:
                continue
            q=search_queries(plan,t)
            draft=load(file('draft',i))['draft']
            reserve=[r['id'] for r in load(file('expanded',i))['rows']]
            candidates=shortlist(lib,q,draft,reserve,[])
            targets=set(allowed(i,TRAIN))
            for m in candidates[:8]:
                refs=evidence(lib,m,q,'')
                if refs:
                    jobs.append((a,scoring_prompt(calls.tok,t,m,plan,refs)))
                    labels.append(dict(task=i,matter=m,qualifies=m in targets))
        for label,margin in zip(labels,logit(calls,jobs)):
            if margin is not None:
                examples.append(dict(margin=margin,**label))
        print('cutoff practice',min(cursor+8,len(ids)),len(examples),flush=True)
    fitted=learn_cutoff(examples)
    fitted.update(examples=len(examples),gold=sum(r['qualifies'] for r in examples),
                  split='TRAIN',target=.78)
    write_rows(HERE/'matter-calibration-examples.jsonl',examples)
    save(output,fitted)
    print('cutoff frozen',fitted,flush=True)
    return fitted


def augment(calls,lib,cohort):
    selection=load(HERE/'matter-calibration.json')
    candidate_cutoff=selection['cutoff']
    source=f'citation-conditions-{cohort}'
    source_file=ROOT/'runs'/source/(source+'.eval.jsonl')
    while not source_file.exists():
        time.sleep(3)
    previous=ROOT/'runs'/f'citation-append-{cohort}'/'answers'
    output=ROOT/'runs'/f'citation-condition-calibrated-{cohort}'
    inputs=rows(source_file)
    for start in range(0,len(inputs),8):
        jobs=[];items=[];batch=[]
        for r in inputs[start:start+8]:
            i=r['task_id']
            if (output/'answers'/(i+'.json')).exists():
                continue
            base=load(previous/(i+'.json'))
            a=account(10000)
            plan=r['plan']
            batch.append((i,base,r,a))
            if candidate_cutoff is None or not plan or plan['mode'] not in {'list','exists'} or not base['selected']:
                continue
            q=request(i)
            for m,c in r['trace'].items():
                v=c['decision']
                if m in base['selected'] or v is None or not v['proof'] or not v['finding']:
                    continue
                if not all(x['status']=='met' for x in v['conditions'].values()):
                    continue
                if 'matters/' in v['finding'] or '##' in v['finding'] or any(
                        x in lib.by_matter and x!=m for x in re.findall(r'\b\d{4}-\d{5}\b',v['finding'])):
                    continue
                jobs.append((a,scoring_prompt(calls.tok,q,m,plan,c['refs'])))
                items.append((i,m,c))
        matches={}
        for (i,m,c),margin in zip(items,logit(calls,jobs)):
            if margin is not None and margin>=candidate_cutoff:
                matches.setdefault(i,[]).append((margin,m,c))
        for i,base,r,a in batch:
            scored=sorted(matches.get(i,[]),key=lambda x:-x[0])[:3]
            lines=[];trace={}
            for margin,m,c in scored:
                v=c['decision']
                sources=[c['refs'][n-1] for n in v['proof']]
                proof=' '.join('['+cite(x['span'],x['name'])+']' for x in sources)
                lines.append(f"- {m} — {v['finding']} {proof}")
                trace[m]=dict(approved=True,check=dict(action='add',refs=sources,margin=margin),decision=v)
            before,sep,after=base['answer'].partition(ANSWER_HEADER)
            if lines and sep:
                answer=before.rstrip()+'\n'+'\n'.join(lines)+'\n'+sep+after
                added=list(trace)
            else:
                answer=base['answer'];added=[];trace={}
            p=r['prompt_tokens']+a['pt'];c=r['completion_tokens']+a['ct']
            save(output/'answers'/(i+'.json'),dict(task_id=i,model='citation-condition-calibrated',answer=answer,
                 selected=base['selected']+added,added=added,removed=[],trace=trace,plan=r['plan'],
                 prompt_tokens=p,completion_tokens=c,trajectory_tokens=p+c))
        print('calibrated matter selection',cohort,min(start+8,len(inputs)),flush=True)
    write_rows(output/(output.name+'.eval.jsonl'),
               [load(output/'answers'/(i+'.json')) for i in (OLD if cohort=='historical' else FRESH)])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('train','historical','fresh'))
    phase=parser.parse_args().phase
    library=Sources()
    calls=Calls(engine())
    register(calls)
    if phase=='train':
        calibrate(calls,library)
    else:
        while not (HERE/'matter-calibration.json').exists():time.sleep(3)
        augment(calls,library,phase)
