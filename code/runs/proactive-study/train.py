"""Online GRPO on active reading, with document and train-split feedback only."""
import json
import re
from pathlib import Path
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from evidence import OUT,ROOT

def rewards(completions,target,source,passages,origin,key,**kwargs):
    scores=[]; archive=[]
    for completion,yes,refs,excerpts,kind,k in zip(completions,target,source,passages,origin,key):
        ans=completion[-1]['content'] or ''
        decision=re.match(r'^\s*[*#\s]*(INCLUDE|EXCLUDE)\b',ans,re.I)
        label=decision.group(1).upper()=='INCLUDE' if decision else None
        cited={int(n) for n in re.findall(r'\[(\d+)\]',ans)}
        valid={n for n in cited if 1<=n<=len(excerpts)}
        phrases=re.findall(r'["“]([^"”\n]{12,220})["”]',ans)
        grounded=any(' '.join(s.lower().split()) in ' '.join(excerpts[n-1].lower().split()) for s in phrases for n in valid)
        score=-1.0 if label!=yes else 0.7
        if label==yes and yes:
            score+=.2*bool(valid)+.45*grounded+.35*bool(set(refs)&valid)-.15*bool(cited-valid)
        scores.append(score)
        archive.append({'key':k,'origin':kind,'target':yes,'decision':label,'grounded':grounded,'reward':score,'answer':ans})
    with (OUT/'practice-rollouts.jsonl').open('a') as f:
        for r in archive:f.write(json.dumps(r)+'\n')
    return scores

def main():
    rows=[json.loads(s) for s in (OUT/'training.jsonl').open()]
    save=ROOT/'checkpoints/proactive-study'
    args=GRPOConfig(output_dir=str(save),model_init_kwargs={'dtype':'bfloat16'},per_device_train_batch_size=4,
        gradient_accumulation_steps=4,num_generations=4,max_completion_length=192,temperature=.85,top_p=.95,top_k=32,
        learning_rate=4e-5,lr_scheduler_type='constant',max_steps=16,beta=0.,loss_type='grpo',
        use_vllm=True,vllm_mode='colocate',vllm_enable_sleep_mode=True,vllm_gpu_memory_utilization=.30,vllm_max_model_length=6144,
        chat_template_kwargs={'enable_thinking':False},bf16=True,gradient_checkpointing=True,logging_steps=1,
        save_steps=2,save_strategy='steps',seed=23,report_to='none')
    trainer=GRPOTrainer(model=str(ROOT/'checkpoints/study-med'),args=args,train_dataset=Dataset.from_list(rows),
        reward_funcs=[rewards],peft_config=LoraConfig(r=16,lora_alpha=32,target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','gate_proj'],task_type='CAUSAL_LM'))
    for cfg in trainer.model.peft_config.values():
        cfg.base_model_name_or_path='saksornr/Qwen3.5-4B-LawFirm-Study-240steps'
    trainer.train();trainer.save_model(str(save/'final'))

if __name__=='__main__':main()
