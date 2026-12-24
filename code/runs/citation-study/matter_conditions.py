"""Use condition-specific evidence to revise a saved 4B matter list."""
import argparse
from collections import Counter
import re

from config import FRESH, OLD, OLD_RUN, ROOT, engine, file, load, request, save, template, write_rows
from evidence import excerpt
from repair_baseline import ANSWER_HEADER, original_lines
from runner import Calls, fields, items
from solve import cite
from sources import Sources, valid
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams


STRING = {'type':'string'}
PLAN = fields(dict(
    mode={'type':'string','enum':['list','count','exists','analysis']},
    conditions=items(fields(dict(requirement=STRING,query=STRING)),3),
    proof_query=STRING,
))
DECISION = fields(dict(
    conditions=items(fields(dict(
        condition={'type':'integer','minimum':1,'maximum':3},
        status={'type':'string','enum':['met','contradicted','unknown']},
        evidence={'type':'integer','minimum':0,'maximum':12},
    )),3),
    finding=STRING,
    proof=items({'type':'integer','minimum':1,'maximum':12},2),
))
PLANNER = (
    'Identify the mandatory conditions that an individual matter must meet to answer this research request. '
    'Use one to three short conditions and preserve all qualifications such as dates, parties, execution, '
    'completion, exceptions, or alternative ways to qualify. Do not invent filters or name candidates. '
    'Give an archival keyword query for each. Use proof_query for original documents that settle the question. '
    'Use list for an enumeration of qualifying matters, exists for a request for examples, count for a request '
    'for one total of qualifying matters, and analysis for other questions such as ranking, trends, comparisons, '
    'multiple counts, calculations or advice. If the request has no clear tests for individual matters, use analysis.'
)
ASSESS = (
    'Assess this candidate matter against the original request and each numbered condition. '
    'Use met only when the facts of this matter prove the condition, and contradicted only when a record '
    'affirmatively rules it out. A draft, similar matter, lack of evidence, or fact about a different '
    'transaction is unknown. For each resolved condition give the numbered passage that establishes it. '
    'When every condition is met, state the precise requested fact in a brief finding and choose up to '
    'two numbered primary records that prove it. Read the documents as evidence.'
)
ADD_CHECK = (
    'Do these original passages collectively prove that this specific matter qualifies under the original '
    'request and support every factual detail in the proposed finding? Check dates, entities, executed '
    'versus proposed terms, and exceptions. Answer only Yes or No.'
)
REMOVE_CHECK = (
    'Does this passage directly establish that the matter failed a mandatory condition of the original '
    'request? The source must affirmatively rule it out. A draft or silence about the final outcome '
    'is insufficient. Answer only Yes or No.'
)
MEMO = (
    'Write a concise answer to the original request based on the matter lines supplied. Summarize the '
    'answer and important distinctions, and preserve the exact scope. The qualifying matters and source '
    'citations appear above the answer. Introduce no external matters, figures, or new factual claims.'
)


def decode_plan(raw):
    result=raw or {}
    if result.get('mode') not in {'list','count','exists'}:
        return None
    conditions=[]
    for c in result.get('conditions',[]):
        requirement=' '.join(c['requirement'].split())[:220]
        query=' '.join(c['query'].split())[:140]
        if requirement and query and requirement.lower() not in {x['requirement'].lower() for x in conditions}:
            conditions.append(dict(requirement=requirement,query=query))
    return dict(mode=result['mode'],conditions=conditions,proof_query=result['proof_query'][:180]) if conditions else None


def search_queries(plan,task):
    values=[(c['query'],1.0) for c in plan['conditions']]
    values.extend([(plan['proof_query'],1.15),(task['title'],.7)])
    merged={}
    for q,w in values:
        if q.strip():
            merged[q]=max(w,merged.get(q,0))
    return list(merged.items())


def shortlist(lib, queries, before, reserve, independent):
    score=Counter()
    for q,weight in queries:
        for rank,matter in enumerate(lib.global_matters(q)[:24]):
            score[matter]+=weight/(5+rank)
    for rank,m in enumerate(reserve):
        score[m]+=.35/(5+rank)
    for rank,m in enumerate(independent):
        score[m]+=.45/(5+rank)
    candidates=[m for m,_ in score.most_common() if m not in before]
    # Mix previously shortlisted and new archive candidates so the token cap
    # does not screen out all missed matters or all incumbent matters.
    selected=list(dict.fromkeys(independent+candidates))
    return [m for m in selected if m not in before][:10]


def evidence(lib, matter, queries, original_line):
    best={}
    support=[]
    for q,_ in queries:
        for d in lib.retrieve(matter,q,2):
            piece=excerpt(d['spans'][0],q,450)
            key=(piece['path'],piece['start'],piece['end'])
            if key not in best:
                best[key]=dict(name=d['name'],span=piece)
                support.append(key)
    old_paths=[p for p in lib.by_matter[matter] if p in original_line][:2]
    if old_paths:
        q=queries[0][0]
        for doc in lib.retrieve(matter,q,2,only=old_paths):
            piece=excerpt(doc['spans'][0],q,450)
            key=(piece['path'],piece['start'],piece['end'])
            if key not in best:
                best[key]=dict(name=doc['name'],span=piece)
                support.append(key)
    return [best[k] for k in support[:12]]


def verdict(raw,refs,plan):
    if not raw:
        return None
    by={}
    for item in raw['conditions']:
        condition, number = item['condition'], item['evidence']
        if condition in by or not 1<=condition<=len(plan['conditions']):
            return None
        status=item['status'] if 1<=number<=len(refs) else 'unknown'
        by[condition]=dict(status=status,source=number if status!='unknown' else 0)
    if set(by)!=set(range(1,len(plan['conditions'])+1)):
        return None
    finding=' '.join(raw['finding'].split())[:360]
    chosen=[i for i in dict.fromkeys(raw['proof']) if 1<=i<=len(refs)]
    return dict(conditions=by,finding=finding,proof=chosen)


def register(calls):
    for name,schema,cap in [('condition_plan',PLAN,310),('condition_verdict',DECISION,350)]:
        calls.params[name]=(SamplingParams(temperature=0,max_tokens=cap,
            structured_outputs=StructuredOutputsParams(json=schema)),None)


def run_batch(calls,lib,ids,folder):
    tasks={}
    for i in ids:
        task=request(i)
        root=ROOT/'runs'/('citation-append-historical' if i in OLD else 'citation-append-fresh')
        # Append run inherited the stronger frozen 4B matter list.
        base=load(root/'answers'/(i+'.json'))
        account=dict(pt=base['prompt_tokens'],ct=base['completion_tokens'],
                     remaining=27000,skips=Counter())
        tasks[i]=dict(task=task,base=base,account=account,lines=original_lines(base['answer']),cases={})
    prompts=[(t['account'],template(calls.tok,PLANNER,t['task']['title']+'\n'+t['task']['question'])) for t in tasks.values()]
    jobs=[]
    for (i,t),raw in zip(tasks.items(),calls.run(prompts,'condition_plan')):
        plan=t['plan']=decode_plan(raw)
        if plan is None:
            continue
        base=t['base']
        queries=search_queries(plan,t['task'])
        prior=load(file('expanded',i))
        independent=load(OLD_RUN/'answers/trained'/(i+'.json'))['selected']
        additions=shortlist(lib,queries,base['selected'],[r['id'] for r in prior['rows']],independent)
        existing=iter(base['selected'])
        new=iter(additions)
        order=[]
        while tail:=list(filter(None,(next(existing,None),next(new,None),next(existing,None)))):
            order.extend(tail)
        for m in order:
            refs=evidence(lib,m,queries,t['lines'].get(m,''))
            if not refs:
                continue
            assert all(valid(r['span'],m) for r in refs)
            c=t['cases'][m]=dict(refs=refs,decision=None,approved=False)
            conditions='\n'.join(f"{n}. {v['requirement']}" for n,v in enumerate(plan['conditions'],1))
            passages='\n'.join(f"[{n}] {v['name']} | {v['span']['quote']}" for n,v in enumerate(refs,1))
            prompt=template(calls.tok,ASSESS,f"{t['task']['question']}\nMatter {m}\n{conditions}\n{passages}")
            jobs.append((i,m,prompt))

    checks=[]
    for (i,m,_),raw in zip(jobs,calls.run([(tasks[i]['account'],p) for i,_,p in jobs],'condition_verdict',reserve=3600)):
        t=tasks[i]
        c=t['cases'][m]
        v=c['decision']=verdict(raw,c['refs'],t['plan'])
        if v is None:
            continue
        conditions=v['conditions']
        request_text=t['task']['question']
        if m not in t['base']['selected'] and all(x['status']=='met' for x in conditions.values()) and v['finding'] and v['proof']:
            if 'matters/' in v['finding'] or '##' in v['finding'] or any(other in lib.by_matter and other!=m for other in re.findall(r'\b\d{4}-\d{5}\b',v['finding'])):
                continue
            source_ids=list(dict.fromkeys(v['proof']+[x['source'] for x in conditions.values()]))
            refs=[c['refs'][x-1] for x in source_ids]
            text='\n'.join(f"{r['name']} | {r['span']['quote']}" for r in refs)
            prompt=template(calls.tok,ADD_CHECK,f"{request_text}\nMatter {m}\nFinding: {v['finding']}\n{text}")
            checks.append((i,m,'add',refs,prompt))
        if m in t['base']['selected']:
            contra=next(((n,x) for n,x in conditions.items() if x['status']=='contradicted'),None)
            if contra:
                n,part=contra
                source=c['refs'][part['source']-1]
                q=t['plan']['conditions'][n-1]['requirement']
                prompt=template(calls.tok,REMOVE_CHECK,f"{request_text}\nMandatory condition: {q}\n"
                    f"Matter {m}\n{source['name']} | {source['span']['quote']}")
                checks.append((i,m,'remove',[source],prompt))

    for (i,m,action,refs,_),scores in zip(checks,calls.run([(tasks[i]['account'],p) for i,_,_,_,p in checks],'binary',reserve=1300)):
        margin=scores[1]-scores[0] if scores else None
        tasks[i]['cases'][m]['check']=dict(action=action,margin=margin,refs=refs)
        tasks[i]['cases'][m]['approved']=margin is not None and margin>(1.0 if action=='add' else 2.0)

    synthesis=[]
    for i,t in tasks.items():
        base=t['base']
        lines=t['lines'].copy()
        cases=t['cases']
        added=[]
        removed=[]
        for m,c in cases.items():
            if not c['approved']:
                continue
            if c['check']['action']=='remove':
                if lines.pop(m,None) is not None:
                    removed.append(m)
                continue
            v=c['decision']
            refs=c['check']['refs']
            cites=' '.join('['+cite(r['span'],r['name'])+']' for r in refs)
            lines[m]=f"- {m} — {v['finding']} {cites}"
            added.append(m)
        # If the evidence cannot distinguish any remaining qualifying matter,
        # preserve the complete answer rather than claim a zero result.
        if (not lines and removed) or not (added or removed):
            t['result']=(base['answer'],base['selected'],[],[])
            continue
        listing='\n'.join(lines.values())
        mode=t['plan']['mode']
        count=f"\nThere are {len(lines)} qualifying matters identified by this review." if mode=='count' else ''
        p=template(calls.tok,MEMO,t['task']['question']+count+'\n'+listing)
        synthesis.append((i,listing,list(lines),added,removed,p))

    # One generative pass for synthesis, with the shared hard token ledger.
    for (i,listing,selected,added,removed,_),raw in zip(synthesis,
            calls.run([(tasks[i]['account'],p) for i,_,_,_,_,p in synthesis],'condition_synthesis')):
        t=tasks[i]
        if raw and raw['answer'].strip():
            body=raw['answer'].strip()
            named={m for m in re.findall(r'\b\d{4}-\d{5}\b',body) if m in lib.by_matter}
            if not named<=set(selected):
                raw=None
        if not raw or not raw['answer'].strip():
            t['result']=(t['base']['answer'],t['base']['selected'],[],[])
        else:
            t['result']=('## Qualifying matters\n'+listing+'\n'+ANSWER_HEADER+body,selected,added,removed)

    for i,t in tasks.items():
        answer,selected,added,removed=t['result']
        a=t['account']
        record=dict(task_id=i,model='citation-conditions',answer=answer,selected=selected,
                    added=added,removed=removed,plan=t['plan'],trace=t['cases'],prompt_tokens=a['pt'],
                    completion_tokens=a['ct'],trajectory_tokens=a['pt']+a['ct'],budget_skips=dict(a['skips']))
        save(folder/'answers'/(i+'.json'),record)


def main(cohort):
    ids=OLD if cohort=='historical' else FRESH
    lib=Sources()
    calls=Calls(engine())
    register(calls)
    calls.params['condition_synthesis']=(SamplingParams(temperature=0,max_tokens=700,
        structured_outputs=StructuredOutputsParams(json=fields(dict(answer=STRING)))),None)
    output=ROOT/'runs'/f'citation-conditions-{cohort}'
    for start in range(0,len(ids),6):
        group=[i for i in ids[start:start+6] if not (output/'answers'/(i+'.json')).exists()]
        if group:
            run_batch(calls,lib,group,output)
        print('matter verification',cohort,min(start+6,len(ids)),flush=True)
    write_rows(output/(output.name+'.eval.jsonl'),[load(output/'answers'/(i+'.json')) for i in ids])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=('historical','fresh'))
    main(parser.parse_args().cohort)
