"""Measure held-out verdicts after changing claim wording and rendering values differently."""
import argparse
import datetime
import re
import random

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import load, rows, save
from near_miss_data import BASE_4B, CHOICES, DATA, DATE, verification_prompt


SYNONYMS = [
    (r'\bnot yet\b','still not'),
    (r'\bdelivered\b','transmitted'),
    (r'\bpayment of\b','payment in the amount of'),
    (r'\bloan facility\b','financing facility'),
    (r'\bunder the agreement\b','pursuant to the agreement'),
    (r'\bwith respect to\b','concerning'),
    (r'\bentered into\b','concluded'),
    (r'\bfinalized\b','made final'),
    (r'\bfully executed\b','executed in full'),
    (r'\bapproved\b','given approval'),
    (r'\bwritten notice\b','notice in writing'),
    (r'\bon behalf of\b','representing'),
]


def restate(claim):
    result=DATE.sub(lambda m:f"{m['day']} {m['month']} {m['year']}",claim)
    result=re.sub(r'\$(\d[\d,]*(?:\.\d+)?)',lambda m:'USD '+m[1].replace(',',''),result)
    result=re.sub(r'\b(?:was|were) not (signed|executed|delivered|filed|paid)\b',
                  lambda m: ('were' if m.group().lower().startswith('were') else 'was')+
                  ' left '+{'signed':'unsigned','executed':'unexecuted','delivered':'undelivered',
                           'filed':'unfiled','paid':'unpaid'}[m[1].lower()],result,flags=re.I)
    for spelling,synonym in SYNONYMS:
        result=re.sub(spelling,synonym,result,flags=re.I)
    # Require a real wording change for inclusion in this stress set.
    return result if result!=claim else None


def novel_restatement(claim):
    month_numbers={datetime.date(2000,i,1).strftime('%B'):i for i in range(1,13)}
    text=DATE.sub(lambda m:f"{m['year']}-{month_numbers[m['month']]:02d}-{int(m['day']):02d}",claim)
    text=re.sub(r'\$(\d[\d,]*(?:\.\d+)?)',lambda m:m[1]+' US dollars',text)
    text=re.sub(r'\b(was|were) (not )?signed\b',
                lambda x: ('did not bear' if x[2] else 'bore')+' the required signature',text,flags=re.I)
    text=re.sub(r'\b(was|were) (not )?executed\b',
                lambda x:x[1]+' '+('left unexecuted' if x[2] else 'executed in a final act'),text,flags=re.I)
    for source,target in SYNONYMS:
        text=re.sub(source,target,text,flags=re.I)
    return text if text!=claim else None


def main(robust=False):
    selection=load(DATA/('robust-selection.json' if robust else 'selection.json'))
    rng=random.Random(614)
    raw=rows(DATA/'passage-test.jsonl')
    rng.shuffle(raw)
    if robust:
        old_stress=[g['path'] for g in raw if restate(g['claim'])][:180]
        trainer_rng=random.Random(29)
        original_training=rows(DATA/'train.jsonl')
        dates=[r for r in original_training if r['kind']=='date']
        amounts=[r for r in original_training if r['kind']=='amount']
        statuses=[r for r in original_training if r['kind'] not in {'date','amount'}]
        sampled=trainer_rng.sample(dates,90)+trainer_rng.sample(amounts,90)+trainer_rng.sample(statuses,180)
        trainer_rng.shuffle(sampled)
        trainer_rng.shuffle(rows(DATA/'development.jsonl'))
        first_test=rows(DATA/'passage-test.jsonl')
        trainer_rng.shuffle(first_test)
        excluded=set(old_stress)|{g['path'] for g in first_test[:180]}
        examples=[(new,g['evidence']) for g in raw if g['path'] not in excluded
                  and (new:=novel_restatement(g['claim']))][:180]
    else:
        examples=[(new,g['evidence']) for g in raw if (new:=restate(g['claim']))][:180]
    assert len(examples)>=100
    tok=AutoTokenizer.from_pretrained(BASE_4B,local_files_only=True)
    tok.padding_side='right'
    model=AutoModelForCausalLM.from_pretrained(BASE_4B,dtype=torch.bfloat16,local_files_only=True).to('cuda')
    model=PeftModel.from_pretrained(model,selection['checkpoint'])
    model.eval()
    base=model.get_base_model()
    tokens=[tok.encode(c,add_special_tokens=False)[0] for c in CHOICES]
    weights=base.get_output_embeddings().weight[tokens].detach().float()

    @torch.no_grad()
    def measure():
        confusion=[[0]*3 for _ in range(3)]
        exact=0
        for offset in range(0,len(examples),8):
            group=examples[offset:offset+8]
            prompts=[verification_prompt(tok,c,[p]) for c,options in group for p in options]
            batch=tok(prompts,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
            hidden=base.model(**batch,use_cache=False).last_hidden_state
            last=batch.attention_mask.sum(1)-1
            pred=(hidden[torch.arange(len(prompts),device='cuda'),last].float()@weights.T).argmax(-1).tolist()
            for start in range(0,len(pred),3):
                exact+=pred[start:start+3]==[0,1,2]
                for k,v in enumerate(pred[start:start+3]):
                    confusion[k][v]+=1
        return dict(groups=len(examples),accuracy=sum(v[i] for i,v in enumerate(confusion))/(3*len(examples)),
                    full_triplet=exact/len(examples),confusion=confusion)

    with model.disable_adapter():
        stock=measure()
    trained=measure()
    results=dict(stock=stock,trained=trained,checkpoint=selection['step'])
    if robust:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        earlier=load(DATA/'selection.json')['checkpoint']
        from pathlib import Path
        set_peft_model_state_dict(model,load_file(Path(earlier)/'adapter_model.safetensors',device='cpu'))
        results['earlier']=measure()
    save(DATA/('robust-reworded-test.json' if robust else 'reworded-test.json'),results)
    print(results,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--robust',action='store_true')
    main(p.parse_args().robust)
