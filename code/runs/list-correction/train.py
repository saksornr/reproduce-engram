"""Update a student LoRA with feedback on its full revised list."""
import json,random,sys,time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import BASE,VERIFIER,OUTMODEL,HERE,TRAIN,DEV,STUDY,allowed,file,load,save,set_metrics,training_ids
from policy import inputs,objective

def main():
    torch.manual_seed(79); rng=random.Random(79)
    train=training_ids()
    for _ in range(900):
        if all(file('expanded',i).exists() for i in train+DEV):break
        time.sleep(4)
    model=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,local_files_only=True).to('cuda')
    model=PeftModel.from_pretrained(model,VERIFIER,is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True);tok.padding_side='left'
    base=model.get_base_model(); decoder=base.model
    no,yes=[tok.encode(s,add_special_tokens=False)[0] for s in ['No','Yes']]
    direction=(base.get_output_embeddings().weight[yes].float()-base.get_output_embeddings().weight[no].float()).detach()
    encoded={}; members={}; targets={}; draft={}
    for i in train+DEV:
        ms,ps=inputs(tok,i);members[i]=ms
        encoded[i]=tok(ps,add_special_tokens=False,truncation=True,max_length=1050)['input_ids']
        targets[i]=allowed(i,TRAIN if i in TRAIN else DEV)
        draft[i]=load(file('draft',i))['draft']
    def forward(seq):
        # Right pad for the decoder and read the last actual token for each prompt.
        length=max(map(len,seq))
        ids=torch.tensor([s+[tok.pad_token_id]*(length-len(s)) for s in seq],device='cuda')
        pos=torch.tensor([len(s)-1 for s in seq],device='cuda')
        mask=torch.arange(length,device='cuda')[None,:]<=pos[:,None]
        h=decoder(input_ids=ids,attention_mask=mask.long(),use_cache=False).last_hidden_state
        return h[torch.arange(len(seq),device='cuda'),pos].float()@direction
    def blocks(seq):return [seq[j:j+5] for j in range(0,len(seq),5)]
    @torch.no_grad()
    def predict(i):return torch.cat([forward(b) for b in blocks(encoded[i])])
    history=[]
    def validate(step):
        model.eval()
        scores={i:predict(i).cpu().tolist() for i in DEV if targets[i] is not None}
        curves=[]
        for t in [-3,-2,-1,0,1,2,3,4,5,6,7,8]:
            metrics=[set_metrics([m for m,v in zip(members[i],s) if v>t],targets[i]) for i,s in scores.items()]
            averages={k:sum(x[k] for x in metrics)/len(metrics) for k in metrics[0]}
            curves.append(dict(threshold=t,utility=averages['f1']+.35*averages['exact'],**averages))
        best=max(curves,key=lambda c:(c['utility'],c['precision']))
        history.append(dict(step=step,**best));save(HERE/'development.json',history)
        print('development',step,best,flush=True);model.train()
    validate(0)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5)
    OUTMODEL.mkdir(exist_ok=True)
    step=0; update_tasks=3; log=(HERE/'practice.jsonl').open('w')
    for epoch in range(2):
        order=train[:];rng.shuffle(order)
        for start in range(0,len(order),update_tasks):
            group=order[start:start+update_tasks];optimizer.zero_grad()
            for i in group:
                gold=set(targets[i]);ms=members[i];initial=set(draft[i])
                y=torch.tensor([float(m in gold) for m in ms],device='cuda')
                d=torch.tensor([float(m in initial) for m in ms],device='cuda')
                # Differentiate the complete-list objective, then replay its exact score
                # derivatives in small forward/backward batches to bound GPU memory.
                detached=predict(i).detach().requires_grad_()
                loss=objective(detached,y,d,len(gold));grad,=torch.autograd.grad(loss,detached)
                if not torch.isfinite(grad).all():raise ValueError(i)
                idx=0
                for b in blocks(encoded[i]):
                    score=forward(b);score.backward(grad[idx:idx+len(b)]/len(group));idx+=len(b)
                after=[m for m,v in zip(ms,detached.tolist()) if v>0]
                log.write(json.dumps(dict(task_id=i,epoch=epoch,initial=sorted(initial),revised=after,
                    before=set_metrics(initial,gold),after=set_metrics(after,gold),loss=loss.item()))+'\n')
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();step+=1
            if step%2==0:
                cfg=model.peft_config['default'];cfg.base_model_name_or_path='saksornr/Qwen3.5-4B-LawFirm-Study-Merged'
                dest=OUTMODEL/f'step-{step:02d}';model.save_pretrained(dest);save(dest/'completed.json',dict(step=step))
            print('optimizer update',step,flush=True);log.flush()
            if step in (12,24,36,46):validate(step)
    log.close()
    winner=max((r for r in history if r['step']),key=lambda r:(r['utility'],r['precision'],-r['step']))
    save(HERE/'selection.json',dict(selected=winner,frozen_control=history[0],steps=step,train_tasks=len(train),dev_tasks=sum(targets[i] is not None for i in DEV)))
if __name__=='__main__':main()
