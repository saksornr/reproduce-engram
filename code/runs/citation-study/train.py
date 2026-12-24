"""Fit independent cross-validation adapters and a final student source ranker."""
import argparse
import collections
import math
import random
import time
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer
from config import *
from evidence import LETTERS,options,rank_prompt
from sources import Sources

CHECKS=(8,16,24)
def main(fold):
    while not all((HERE/f).exists() for f in ('practice.json','extra-study-cost.json')):time.sleep(3)
    dest=HERE/('cv-'+str(fold)) if fold>=0 else MODELS
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'finished.json').exists():return
    torch.manual_seed(79);rng=random.Random(79)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,local_files_only=True).to('cuda')
    model=PeftModel.from_pretrained(model,PARENT,is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    base=model.get_base_model()
    symbols=list(LETTERS)+['Z']
    tokenids=[tok.encode(s,add_special_tokens=False) for s in symbols]
    assert all(len(ids)==1 for ids in tokenids)
    head=base.get_output_embeddings().weight[[x[0] for x in tokenids]].detach().float()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5)

    def forward(prompts):
        enc=tok(prompts,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
        hidden=base.model(**enc,use_cache=False).last_hidden_state
        last=enc.attention_mask.sum(1)-1
        return hidden[torch.arange(len(prompts),device='cuda'),last].float()@head.T
    tok.padding_side='right'
    data=rows(HERE/'train.jsonl')+rows(HERE/'extra-practice.jsonl')
    buckets=collections.defaultdict(list); seen=set()
    for t in data:
        if fold>=0 and t['origin']=='benchmark' and t['fold']==fold:continue
        if not t['positive'] or not t['negative']:continue
        t['prompt']=rank_prompt(tok,t['question'],t['options'])
        buckets[t['origin']].append(t)
    if not all(buckets[k] for k in ['self-study','benchmark']):raise RuntimeError('Missing verified training signal')
    for bucket in buckets.values():rng.shuffle(bucket)
    cursors=collections.Counter()
    def pick(source):
        bucket=buckets[source];n=cursors[source];cursors[source]+=1
        if n and n%len(bucket)==0:rng.shuffle(bucket)
        return bucket[n%len(bucket)]
    validation=[]
    if fold>=0:
        lib=Sources()
        for t in data:
            if t['origin']!='benchmark' or t['fold']!=fold:continue
            key=(t['source'],t['matter'])
            if key in seen:continue
            seen.add(key)
            ds=lib.retrieve(t['matter'],t['question'])
            opts=options(ds,t['question']); paths=[d['path'] for d in opts]
            validation.append((rank_prompt(tok,t['question'],opts),paths,t['criteria'],t['source']))
    def validate(step):
        model.eval();pred=[]
        with torch.no_grad():
            for s in range(0,len(validation),4):
                batch=validation[s:s+4];out=forward([x[0] for x in batch]).tolist()
                for (_,paths,criteria,tid),logits in zip(batch,out):
                    ranked=sorted(range(len(paths)),key=lambda j:-logits[j])
                    for c in criteria:
                        pos=next((r for r,j in enumerate(ranked,1) if paths[j] in c['paths']),None)
                        pred.append(dict(task=tid,criterion=c['criterion'],rank=pos))
        write_rows(dest/f'validation-{step}.jsonl',pred);model.train()
    log=[]
    if fold>=0:validate(0)
    for step in range(1,25):
        model.train();opt.zero_grad();stats=collections.Counter()
        batch=[pick(k) for _ in range(8) for k in ('benchmark','self-study')]
        for j in range(0,len(batch),4):
            sub=batch[j:j+4];out=forward([t['prompt'] for t in sub])
            losses=[]
            for scores,t in zip(out,sub):
                paths=[d['path'] for d in t['options']]
                good=[i for i,p in enumerate(paths) if p in t['positive']]
                bad=[i for i,p in enumerate(paths) if p in t['negative']]
                pos=scores[good];neg=scores[bad]
                pair=F.softplus(neg[:,None]-pos[None,:]).mean()
                # Four two-choice rollouts. A second supporting file can add evidence;
                # verified irrelevant extra files reduce reward. Unknowns stay masked.
                ids=good+bad+[12]; logits=scores[ids]
                stop=len(ids)-1
                dist=torch.distributions.Categorical(logits=logits)
                first=dist.sample((4,))
                second_logits=logits.expand(4,-1).clone()
                second_logits.scatter_(1,first[:,None],float('-inf'))
                second_logits[:,stop]=logits[stop]
                d2=torch.distributions.Categorical(logits=second_logits)
                second=d2.sample()
                reward=(first<len(good)).float()-( (first>=len(good)) & (first<stop)).float()
                extra=torch.where(second<len(good),.15,torch.where(second==stop,0.,-.55))
                reward+=torch.where(first==stop,0.,extra)
                adv=(reward-reward.mean())/reward.std(unbiased=False).clamp_min(.1)
                pg=-(adv*(dist.log_prob(first)+torch.where(first==stop,0.,d2.log_prob(second)))).mean()
                loss=pair+.4*F.softplus(scores[12]-pos).mean()+(.25*pg if step>8 else 0)
                losses.append(loss);stats['draws']+=4 if step>8 else 0
                stats['reward']+=float(reward.mean().detach());stats['varied']+=int(reward.max()>reward.min())
            (torch.stack(losses).sum()/len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        stats.update(step=step);log.append(dict(stats))
        if fold<0 and step%2==0:
            p=dest/f'step-{step:02d}';model.save_pretrained(p)
            save(p/'completed.json',dict(step=step))
        if fold>=0 and step in CHECKS:validate(step)
        print('fold',fold,'update',step,'varied groups',stats['varied'],flush=True)
    save(dest/'finished.json',dict(steps=24,usable={k:len(b) for k,b in buckets.items()},log=log))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('fold',type=int,choices=(-1,0,1,2));main(ap.parse_args().fold)

