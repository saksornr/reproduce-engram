"""Freeze the verifier, locate supporting source lines, and compare repaired answers."""
import argparse
import collections
import math
import re
import time

from config import FRESH, OLD, ROOT, load, rows, save, stable, write_rows
from near_miss_data import BASE_4B, CHOICES, DATA, verification_prompt
from repair_baseline import ANSWER_HEADER
from runner import Calls
from solve import cite
from sources import terms, valid
from vllm import LLM, SamplingParams


def near_miss_engine():
    return LLM(model=str(BASE_4B),language_model_only=True,enable_lora=True,
               max_lora_rank=16,max_model_len=4096,max_num_seqs=64,
               kv_cache_memory_bytes=3*1024**3,gpu_memory_utilization=.24,seed=79)


def account(limit):
    return dict(pt=0,ct=0,remaining=limit,skips=collections.Counter())


def register(calls):
    ids=[calls.tok.encode(c,add_special_tokens=False)[0] for c in CHOICES]
    assert len(set(ids))==3
    calls.params['near_miss_abc']=(SamplingParams(temperature=0,max_tokens=1,
        logprobs=3,logprob_token_ids=ids,allowed_token_ids=ids),ids)


def distribution(logs):
    if logs is None:
        return None
    largest=max(logs)
    exps=[math.exp(x-largest) for x in logs]
    return [x/sum(exps) for x in exps]


def calibration(calls,adapter,mode):
    path=DATA/f'criteria-{mode}.json'
    if path.exists():
        return load(path)
    development=sorted(rows(DATA/'development.jsonl'),key=lambda g:stable('vllm-calibration:'+g['path']))[:180]
    prompts=[];labels=[]
    for g in development:
        for k,p in enumerate(g['evidence']):
            prompts.append((account(2000),verification_prompt(calls.tok,g['claim'],[p])))
            labels.append(k)
    probs=[]
    for offset in range(0,len(prompts),72):
        probs.extend(distribution(x) for x in calls.run(prompts[offset:offset+72],'near_miss_abc',adapter))
    assert all(p is not None for p in probs)
    cutoffs={}
    for label in (0,1):
        for cutoff in (.55,.65,.75,.85,.9,.95,.98):
            hits=[y for y,p in zip(labels,probs) if p[label]>=cutoff]
            if len(hits)>=12 and hits.count(label)/len(hits)>=.90:
                cutoffs[CHOICES[label]]=dict(cutoff=cutoff,correct=hits.count(label),predictions=len(hits))
                break
        else:
            cutoffs[CHOICES[label]]=dict(cutoff=None,correct=0,predictions=0)
    result=dict(cutoffs=cutoffs,dev_groups=len(development),
                accuracy=sum(y==max(range(3),key=p.__getitem__) for y,p in zip(labels,probs))/len(labels))
    save(path,result)
    return result


def fact(condition):
    text=condition['requirement'].strip().rstrip('.')
    text=re.sub(r'\bmust be\b','is',text,flags=re.I)
    text=re.sub(r'\bmust have been\b','was',text,flags=re.I)
    text=re.sub(r'\bmust have\b','has',text,flags=re.I)
    return re.sub(r'\bmust\b','',text,flags=re.I)


def select_passages(condition,refs):
    words=set(terms(condition['requirement']+' '+condition['query']))
    def similarity(ref):
        combined=ref['name']+' '+ref['span']['quote']
        return len(words & set(terms(combined)))
    selected=[]
    for ref in sorted(refs,key=similarity,reverse=True):
        if ref['span']['path'] in {r['span']['path'] for r in selected}:
            continue
        selected.append(ref)
        if len(selected)==3:
            break
    return selected


def strongest(proposals,cutoffs):
    support=cutoffs['A']['cutoff']
    contradiction=cutoffs['B']['cutoff']
    passed=max(proposals,key=lambda x:x[0][0],default=None)
    opposed=max(proposals,key=lambda x:x[0][1],default=None)
    if contradiction is not None and opposed and opposed[0][1]>=contradiction:
        return 'contradicted',opposed[1]
    if support is not None and passed and passed[0][0]>=support:
        return 'supported',passed[1]
    return 'unknown',None


def rendered(base,candidates):
    old,sep,summary=base['answer'].partition(ANSWER_HEADER)
    if not sep or not candidates:
        return base['answer'],[]
    lines=[]
    for matter,refs in candidates:
        pieces=['“'+ ' '.join(r['span']['quote'].split())+'” ['+cite(r['span'],r['name'])+']' for r in refs]
        lines.append(f"- {matter} — "+' '.join(pieces))
    return old.rstrip()+'\n'+'\n'.join(lines)+'\n'+sep+summary,[m for m,_ in candidates]


def evaluate(calls,cohort,adapter,thresholds,mode):
    run=ROOT/'runs'/f'near-miss-{mode}-{cohort}'
    inputs=ROOT/'runs'/f'citation-conditions-{cohort}'/'answers'
    previous=ROOT/'runs'/f'citation-append-{cohort}'/'answers'
    ids=OLD if cohort=='historical' else FRESH
    for offset in range(0,len(ids),8):
        batch=[];jobs=[];pointers=[]
        for i in ids[offset:offset+8]:
            if (run/'answers'/(i+'.json')).exists():
                continue
            item=load(inputs/(i+'.json'))
            base=load(previous/(i+'.json'))
            plan=item['plan']
            ledger=account(13000)
            selected=collections.defaultdict(lambda:collections.defaultdict(list))
            batch.append((i,item,base,ledger,selected))
            if not plan or plan['mode'] not in {'list','exists'} or not base['selected'] or thresholds['A']['cutoff'] is None:
                continue
            for matter,c in item['trace'].items():
                if matter in base['selected']:
                    continue
                for n,condition in enumerate(plan['conditions']):
                    claim=f"For matter {matter}: {fact(condition)}"
                    for ref in select_passages(condition,c['refs']):
                        jobs.append((ledger,verification_prompt(calls.tok,claim,[ref['span']['quote']])))
                        pointers.append((selected,matter,n,ref))
        scored=calls.run(jobs,'near_miss_abc',adapter)
        for (selected,matter,n,ref),out in zip(pointers,scored):
            p=distribution(out)
            if p:
                selected[matter][n].append((p,ref))
        for i,item,base,ledger,judgments in batch:
            accepted=[];original_proofs={};counts=collections.Counter()
            registry={x for x in item['trace']}|set(base['selected'])
            for matter,results in judgments.items():
                condition_results=[strongest(p,thresholds) for _,p in sorted(results.items())]
                counts.update(outcome for outcome,_ in condition_results)
                if len(condition_results)!=len(item['plan']['conditions']) or any(s!='supported' for s,_ in condition_results):
                    continue
                unique=[]
                for _,ref in condition_results:
                    assert valid(ref['span'],matter)
                    if ref not in unique:
                        unique.append(ref)
                if any(m!=matter and m in registry for ref in unique for m in re.findall(r'\b\d{4}-\d{5}\b',ref['span']['quote'])):
                    continue
                accepted.append((matter,unique))
                original_proofs[matter]=unique
                if len(accepted)==3:
                    break
            answer,added=rendered(base,accepted)
            p=item['prompt_tokens']+ledger['pt'];c=item['completion_tokens']+ledger['ct']
            save(run/'answers'/(i+'.json'),dict(task_id=i,model=f'near-miss-{mode}-4b',
                 answer=answer,selected=base['selected']+added,added=added,
                 sources={m:original_proofs[m] for m in added},verdict_counts=dict(counts),
                 prompt_tokens=p,completion_tokens=c,trajectory_tokens=p+c))
        print(mode,cohort,min(offset+8,len(ids)),flush=True)
    write_rows(run/(run.name+'.eval.jsonl'),[load(run/'answers'/(i+'.json')) for i in ids])


def main(cohort,robust=False):
    config_file=DATA/('robust-selection.json' if robust else 'selection.json')
    while not config_file.exists():
        time.sleep(4)
    selected=load(config_file)
    calls=Calls(near_miss_engine())
    register(calls)
    comparisons=[('robust',selected['checkpoint'])] if robust else [('stock',None),('trained',selected['checkpoint'])]
    for mode,adapter in comparisons:
        thresholds=calibration(calls,adapter,mode)['cutoffs']
        print('cutoffs',adapter,thresholds,flush=True)
        evaluate(calls,cohort,adapter,thresholds,mode)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cohort',choices=('historical','fresh'))
    p.add_argument('--robust',action='store_true')
    args=p.parse_args()
    main(args.cohort,args.robust)
