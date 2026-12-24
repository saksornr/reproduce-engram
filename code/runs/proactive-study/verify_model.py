"""Train the same 4B student to choose between two evidence decisions."""
import json,random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig,get_peft_model
from evidence import ROOT,OUT

SYSTEM='Read the request and the original evidence about this single candidate. Are all requested qualifying conditions supported by the evidence? Check actual status, dates, terms and role. A shared topic or a proposed transaction alone is insufficient. Answer Yes or No.'

def messages(text):return [{'role':'system','content':SYSTEM},{'role':'user','content':text}]

def main():
    model_dir=ROOT/'checkpoints/proactive-study-midpoint';dest=ROOT/'checkpoints/proactive-study-verifier'
    model=AutoModelForCausalLM.from_pretrained(model_dir,dtype=torch.bfloat16,local_files_only=True).to('cuda')
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True);tok.padding_side='left'
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','gate_proj']))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    labels=torch.tensor([tok.encode(x,add_special_tokens=False)[0] for x in ['No','Yes']],device='cuda')
    rows=list(map(json.loads,(OUT/'training.jsonl').open()));rng=random.Random(37);rng.shuffle(rows)
    prompts=[tok.apply_chat_template(messages(r['prompt'][-1]['content']),tokenize=False,enable_thinking=False,add_generation_prompt=True) for r in rows]
    xs=tok(prompts,add_special_tokens=False,truncation=True,max_length=3600)['input_ids']
    train=list(zip(xs,[int(r['target']) for r in rows]))
    torch.manual_seed(37);opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5)
    model.train();opt.zero_grad()
    stats=[];correct=0
    for i in range(0,len(train),2):
        block=train[i:i+2];batch=tok.pad([{'input_ids':x} for x,y in block],padding=True,return_tensors='pt').to('cuda')
        target=torch.tensor([y for x,y in block],device='cuda')
        out=model(**batch,use_cache=False,logits_to_keep=1)
        logits=out.logits[:,-1,labels].float()
        loss=torch.nn.functional.cross_entropy(logits,target);(loss/2).backward(); stats.append(loss.item())
        correct+=int((logits.argmax(-1)==target).sum().item())
        if (i//2+1)%2==0 or i+2>=len(train):
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();opt.zero_grad()
        if (i+2)%80==0:print('examples',i+2,'recent loss',round(sum(stats[-40:])/40,3),flush=True)
    cfg=model.peft_config['default'];cfg.base_model_name_or_path='saksornr/Qwen3.5-4B-LawFirm-Study-Merged'
    model.save_pretrained(dest);(OUT/'verifier-training.json').write_text(json.dumps(dict(examples=len(rows),steps=(len(rows)+3)//4,training_accuracy=correct/len(rows),mean_loss=sum(stats)/len(stats))))
if __name__=='__main__':main()
