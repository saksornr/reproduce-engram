"""Data boundaries and shared operations for whole-list correction."""
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / 'runs/proactive-study'
BASE = ROOT / 'checkpoints/proactive-study-midpoint'
VERIFIER = ROOT / 'checkpoints/proactive-study-verifier'
OUTMODEL = ROOT / 'checkpoints/list-correction'
TRAIN = (ROOT / 'runs/grpo-study-med/train.txt').read_text().split()
DEV = (ROOT / 'runs/grpo-study-med/dev.txt').read_text().split()
TEST = (ROOT / 'engram-repro/splits/eval.txt').read_text().split()
OLD, FRESH = TEST[:80], TEST[80:]
assert (len(TRAIN),len(DEV),len(OLD),len(FRESH)) == (106,19,80,45)
assert len(set(TRAIN+DEV+TEST)) == 250

def load(path):
    return json.loads(path.read_text())

def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False)+'\n')
    tmp.replace(path)

def request(tid):
    task=load(ROOT/'data/tasks'/tid/'task.json')
    return {'id':tid,'title':task['title'],'question':task['instructions'].split('\n\nOutput:')[0].strip()}

def allowed(tid, permitted):
    if tid not in permitted: raise ValueError(f'Label outside authorized split: {tid}')
    from engram_repro.grade.rules import classify
    criteria=load(ROOT/'data/tasks'/tid/'task.json')['criteria']
    sets=[r.allow for c in criteria if (r:=classify(c)) and r.kind=='precision']
    if not sets:return None
    if any(s!=sets[0] for s in sets):raise ValueError(f'Inconsistent lists: {tid}')
    return sorted(sets[0])

def training_ids():
    return [i for i in TRAIN if allowed(i,TRAIN) is not None]

def set_metrics(pred,gold):
    p,g=set(pred),set(gold)
    tp=len(p&g); fp=len(p-g); fn=len(g-p)
    return dict(precision=tp/len(p) if p else float(not g),recall=tp/len(g) if g else float(not p),
                f1=2*tp/(len(p)+len(g)) if p or g else 1.,exact=int(p==g),extra=fp,missing=fn)

def file(stage,i):
    return HERE/stage/(i+'.json')

def new_llm(lora=False):
    from vllm import LLM
    return LLM(model=str(BASE),language_model_only=True,enable_lora=lora,max_lora_rank=16,
               max_model_len=24576,max_num_seqs=32,kv_cache_memory_bytes=4294967296,
               gpu_memory_utilization=.32,seed=79)

def template(tok,system,user):
    return tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],
        tokenize=False,enable_thinking=False,add_generation_prompt=True)

def usage(batch):
    return sum(len(a.prompt_token_ids) for a in batch),sum(len(a.outputs[0].token_ids) for a in batch)
