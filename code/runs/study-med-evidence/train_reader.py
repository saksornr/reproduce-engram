"""Train Study-Med on verified train-only evidence packets and successful tool actions."""
import json
import random
from pathlib import Path
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig,SFTTrainer
from engram_repro.env.evidence import EvidenceIndex
from engram_repro.env.prompts import FINAL_FORMAT,research_messages
from engram_repro.env.tools import TOOL_SCHEMAS,SEARCH_SCHEMA
from engram_repro.study.replay_sft import encode_example

root=Path(__file__).resolve().parents[2]
out=root/'checkpoints/study-med-verified-reader'
model=root/'checkpoints/study-med'
tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
ids=set((root/'runs/grpo-study-med/train.txt').read_text().split())
examples=[];manifest=[]
def append(tid,messages,tools,kind,quality):
    assert tid in ids
    encoded=encode_example(tok,messages,tools,8192)
    if encoded:
        examples.append(encoded)
        manifest.append(dict(task_id=tid,kind=kind,verified_fraction=quality))
teacher=root/'runs/study-med-teacher/judged/study-med-teacher.eval.judged.jsonl'
for r in map(json.loads,teacher.open()):
    verdicts=r['judge'].values(); quality=sum(verdicts)/len(verdicts)
    if quality>=0.70 and FINAL_FORMAT.search(r['answer']):
        append(r['task_id'],r['messages']+[dict(role='assistant',content=r['answer'])],None,'answer',quality)
audit=root/'runs/study-med-ranking-audit/judged/study-med-ranking-audit.eval.judged.jsonl'
rollouts=[json.loads(l) for l in (root/'runs/grpo-study-med-research/rollouts.0.jsonl').open()]
best={}
for r in map(json.loads,audit.open()):
    v=r['judge'].values();quality=sum(v)/len(v);row=rollouts[r['rollout']]
    if quality<0.5 or not row['completion'][0].get('tool_calls'):continue
    if quality>best.get(r['task_id'],(-1,None))[0]:best[r['task_id']]=(quality,row)
index=EvidenceIndex(Path((root/'runtime/local-corpus.path').read_text().strip())/'evidence.sqlite3')
tools=[t for t in [*TOOL_SCHEMAS,SEARCH_SCHEMA] if t['function']['name'] in ('read','search')]
for tid,(quality,row) in best.items():
    task=json.loads((root/'data/tasks'/tid/'task.json').read_text())
    append(tid,research_messages(task,index,typed_tools_only=True)+[row['completion'][0]],tools,'tool call',quality)
if sum(x['kind']=='answer' for x in manifest)<12:
    raise ValueError('Insufficient verified teacher answers for the reader pilot')
random.Random(17).shuffle(examples)
out.mkdir(exist_ok=True)
(out/'training-examples.json').write_text(json.dumps(manifest,indent=2))
args=SFTConfig(output_dir=str(out),num_train_epochs=2,per_device_train_batch_size=1,gradient_accumulation_steps=4,
               learning_rate=4e-5,lr_scheduler_type='cosine',warmup_steps=1,bf16=True,gradient_checkpointing=True,
               model_init_kwargs={'dtype':'bfloat16'},max_length=8192,completion_only_loss=True,save_strategy='no',
               logging_steps=2,report_to='none',seed=17)
trainer=SFTTrainer(model=str(model),processing_class=tok,train_dataset=Dataset.from_list(examples),args=args,
                   peft_config=LoraConfig(r=16,lora_alpha=32,target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','gate_proj'],task_type='CAUSAL_LM'))
trainer.train()
for cfg in trainer.model.peft_config.values():
    cfg.base_model_name_or_path='saksornr/Qwen3.5-4B-LawFirm-Study-240steps'
    cfg.revision='7a1feeaea6ef56e838027f995afe3b6d801e6c65'
trainer.save_model(str(out/'final'))
