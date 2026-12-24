"""Train an A/B/C evidence verifier from the stock 4B and synthetic contrast sets."""
import argparse
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import rows, save
from near_miss_data import BASE_4B, CHOICES, DATA, OUT, reword_training, verification_prompt


STEPS = (12,24,36)


def main(robust=False):
    while not (DATA/'data.json').exists():
        time.sleep(3)
    torch.manual_seed(29)
    rng=random.Random(29)
    tok=AutoTokenizer.from_pretrained(BASE_4B,local_files_only=True)
    tok.padding_side='right'
    model=AutoModelForCausalLM.from_pretrained(BASE_4B,dtype=torch.bfloat16,local_files_only=True).to('cuda')
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,task_type='CAUSAL_LM',
                                         target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','gate_proj']))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    base=model.get_base_model()
    letters=[tok.encode(x,add_special_tokens=False) for x in CHOICES]
    assert all(len(x)==1 for x in letters)
    weights=base.get_output_embeddings().weight[[x[0] for x in letters]].detach().float()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=7e-5)
    training=rows(DATA/'train.jsonl')
    dev=rows(DATA/'development.jsonl')
    test=rows(DATA/'passage-test.jsonl')
    sets=[{r['matter'] for r in xs} for xs in (training,dev,test)]
    assert not any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)])
    dates=[g for g in training if g['kind']=='date']
    amounts=[g for g in training if g['kind']=='amount']
    statuses=[g for g in training if g['kind'] not in {'date','amount'}]
    training=rng.sample(dates,90)+rng.sample(amounts,90)+rng.sample(statuses,180)
    rng.shuffle(training)
    # Sample an equal number of each verdict by training on complete sets.
    rng.shuffle(dev)
    rng.shuffle(test)
    dev=dev[:112]
    test=test[:180]

    def inputs(group, style=None):
        prompts=[]
        for r in group:
            claim=reword_training(r['claim'],style) if style is not None else r['claim']
            for e in r['evidence']:
                prompts.append(verification_prompt(tok,claim,[e]))
        return prompts

    def forward(prompts):
        enc=tok(prompts,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
        h=base.model(**enc,use_cache=False).last_hidden_state
        last=enc.attention_mask.sum(dim=1)-1
        return h[torch.arange(len(prompts),device='cuda'),last].float()@weights.T

    def evaluate(examples,style=None):
        model.eval()
        correct=[0,0,0]
        strict=0
        confusion=[[0,0,0] for _ in range(3)]
        with torch.no_grad():
            for n in range(0,len(examples),8):
                batch=examples[n:n+8]
                decisions=forward(inputs(batch,style)).argmax(-1).tolist()
                for offset in range(0,len(decisions),3):
                    triple=decisions[offset:offset+3]
                    strict+=triple==[0,1,2]
                    for k,pred in enumerate(triple):
                        correct[k]+=k==pred
                        confusion[k][pred]+=1
        model.train()
        return dict(groups=len(examples),accuracy=sum(correct)/(3*len(examples)),
                    full_triplet=strict/len(examples),per_class=[n/len(examples) for n in correct],
                    confusion=confusion)

    output=OUT.with_name(OUT.name+'-robust') if robust else OUT
    output.mkdir(parents=True,exist_ok=True)
    history=[]
    with model.disable_adapter():
        initial=evaluate(dev)
    print('untuned',initial,flush=True)
    history.append(dict(step=0,development=initial))
    for step in range(1,37):
        selected=training[(step-1)*10:step*10]
        assert len(selected)==10
        opt.zero_grad()
        total=0
        for n in range(0,len(selected),2):
            group=selected[n:n+2]
            style=(step+n//2)%3 if robust and n!=0 else None
            logits=forward(inputs(group,style))
            targets=torch.arange(3,device='cuda').repeat(len(group))
            loss=F.cross_entropy(logits,targets)
            total+=loss.item()
            (loss/5).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if step%3==0:
            print('step',step,'loss',round(total/5,4),flush=True)
        if step in STEPS:
            path=output/f'step-{step:02d}'
            model.save_pretrained(path)
            score=evaluate(dev)
            row=dict(step=step,development=score)
            if robust:
                row['reworded_development']=evaluate(dev,2)
            history.append(row)
            print('development',step,score,flush=True)
    # Keep the held-out passage set outside checkpoint selection.
    def rank(row):
        verbatim=row['development']
        alternative=row.get('reworded_development',verbatim)
        return min(verbatim['full_triplet'],alternative['full_triplet']), (verbatim['accuracy']+alternative['accuracy'])/2, -row['step']
    winner=max(history[1:],key=rank)
    with model.disable_adapter():
        initial_test=evaluate(test)
    path=output/f"step-{winner['step']:02d}"
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model,load_file(path/'adapter_model.safetensors',device='cpu'))
    trained_test=evaluate(test)
    save(DATA/('robust-selection.json' if robust else 'selection.json'),dict(step=winner['step'],history=history,base_passage_test=initial_test,
                                   held_out_passage_test=trained_test,training_groups_seen=360,
                                   checkpoint=str(path)))
    print('frozen',winner['step'],trained_test,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--robust',action='store_true')
    main(parser.parse_args().robust)
