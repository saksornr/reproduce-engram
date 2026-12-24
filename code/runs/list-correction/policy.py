"""Whole-list reward and source evidence for add, retain and remove decisions."""
from pathlib import Path
from common import file,load,template

SYSTEM=('Revise the complete qualifying list. For the candidate below decide whether the evidence '
        'establishes every condition in the request. Retain or add it only if supported. '
        'Related topics, draft terms and anticipated events are insufficient. Answer Yes or No.')

def evidence(d):
    path=Path(d['path'])
    return f"{path.parent.name}/{path.name} | {d['quote'][:230]} | "+(d['passages'][0][:440] if d['passages'] else '')

def inputs(tok,tid):
    task=load(file('expanded',tid));first=load(file('draft',tid))
    prior=', '.join(first['draft']) or '(empty)'
    intro=f"Request: {task['question']}\nInitial qualifying list: {prior}\nFollow-up searches: "+' / '.join(first['queries'])
    prompts=[]
    for r in task['rows']:
        text=f"{intro}\nCandidate: {r['id']}\nMatter notes: {r['note'][:420]}\nOriginal sources:\n"+'\n'.join(evidence(d) for d in r['docs'][:4])
        prompts.append(template(tok,SYSTEM,text))
    return [r['id'] for r in task['rows']],prompts

def list_value(selected,truth,gold_count):
    import torch
    tp=(selected*truth).sum(-1);fp=(selected*(1-truth)).sum(-1);fn=gold_count-tp
    denom=2*tp+fp+fn
    f1=torch.where(denom>0,2*tp/denom.clamp_min(1),1.)
    exact=((fp+fn)==0).to(tp.dtype)
    return f1+.35*exact-.12*(fp+fn)/(gold_count+1)

def objective(logits, target, draft, gold_count):
    import torch
    import torch.nn.functional as F
    prob=logits.sigmoid()
    tp=(prob*target).sum();fp=(prob*(1-target)).sum();fn=gold_count-tp
    soft_f1=(2*tp+.01)/(2*tp+fp+fn+.01)
    pos=F.softplus(-logits)*target
    neg=F.softplus(logits)*(1-target)
    # Correct false entries in the actual draft while retaining its true positives.
    supervised=.5*((pos*(1+.4*(1-draft))).sum()/target.sum().clamp_min(1)
                   +(neg*(1+.4*draft)).sum()/(1-target).sum().clamp_min(1))
    with torch.no_grad():
        samples=torch.bernoulli(prob.expand(24,-1))
        rewards=list_value(samples,target,gold_count)-list_value(draft,target,gold_count)
        advantage=(rewards-rewards.mean())/rewards.std(unbiased=False).clamp_min(.08)
    logprob=-F.binary_cross_entropy_with_logits(logits.expand_as(samples),samples,reduction='none').sum(-1)
    pg=-(advantage*logprob).mean()/(len(logits)**.5)
    return supervised+.8*(1-soft_f1)+.18*pg
