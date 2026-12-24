"""Solve using fixed reading packets, self-review, then a frozen Study-Med writer."""
import json
import re
import sys
from pathlib import Path
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from evidence import ROOT, OUT
from prepare import ids
from engram_repro.env.prompts import SYSTEM_PROMPT

def main():
    mode=sys.argv[1]; raw=mode=='raw'; trained=mode=='trained'; split=sys.argv[2] if len(sys.argv)>2 else 'eval'
    name=f'proactive-{mode}'+('' if split=='eval' else '-'+split)
    run=ROOT/'runs'/name; run.mkdir(exist_ok=True)
    transcript=run/(name+'.eval.jsonl'); done={r['task_id'] for r in map(json.loads,transcript.open())} if transcript.exists() else set()
    folder=OUT/'packets'/(split+('-raw' if raw else '')); tasks=[i for i in ids(split) if i not in done]
    if not tasks:return
    opts={'enable_lora':True,'max_lora_rank':16} if trained else {}
    model=LLM(model=str(ROOT/'checkpoints/study-med'),language_model_only=True,seed=23,max_model_len=16384,
              kv_cache_memory_bytes=6442450944,max_num_seqs=40,gpu_memory_utilization=.36,**opts)
    tok=model.get_tokenizer()
    adapter=LoRARequest('practice',1,str(ROOT/'checkpoints/proactive-study/final')) if trained else None
    def gen(messages,length,lora=None):
        prompts=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False) for m in messages]
        return model.generate(prompts,SamplingParams(temperature=0,max_tokens=length),lora_request=lora,use_tqdm=False)
    for start in range(0,len(tasks),8):
        batch=[json.loads((folder/(tid+'.json')).read_text()) for tid in tasks[start:start+8]]
        cards=[c for task in batch for c in task['candidates']]
        reviews=gen([c['prompt'] for c in cards],192,adapter)
        for c,r in zip(cards,reviews):
            c['review']=r.outputs[0].text; c['usage']=[len(r.prompt_token_ids),len(r.outputs[0].token_ids)]
        prompts=[]
        for task in batch:
            body=[]
            for c in task['candidates']:
                rev=c['review']; docs=list(c['docs'].items())
                nums=[int(n)-1 for n in re.findall(r'\[(\d+)\]',rev) if 1<=int(n)<=len(docs)]
                # Include actual excerpts even when a rejection cited no source.
                chosen=list(dict.fromkeys(nums+[0,1]))[:3]
                body.append(c['matter']+'\nResearch note: '+rev+'\n'+ '\n'.join(f'[{i+1}] {docs[i][0]} | {docs[i][1][:590]}' for i in chosen if i<len(docs)))
            prompts.append([dict(role='system',content=SYSTEM_PROMPT.split('Tools:')[0]+
                'Write the final deliverable from the supplied original evidence. Evaluate each requested condition, status, and exception. Research notes are provisional. Use exactly two headings, ## Qualifying matters and ## Answer. Under the first list each qualifying matter with its ID, the correct filenames, and a reason. Under Answer give the requested findings including comparisons, counts, and dates where supported. Do not assert speculative matches.'),
                dict(role='user',content=task['question']+'\n\nCandidate research and source excerpts:\n'+'\n\n'.join(body))])
        answers=gen(prompts,1450)
        with transcript.open('a') as f:
            for task,msgs,r in zip(batch,prompts,answers):
                own=[len(r.prompt_token_ids),len(r.outputs[0].token_ids)]
                inp=own[0]+sum(c['usage'][0] for c in task['candidates']); out=own[1]+sum(c['usage'][1] for c in task['candidates'])
                record=dict(task_id=task['task_id'],model=name,answer=r.outputs[0].text,messages=msgs,candidates=task['candidates'],
                            trajectory_tokens=inp+out,prompt_tokens=inp,completion_tokens=out,finish_reason=r.outputs[0].finish_reason)
                f.write(json.dumps(record)+'\n')
        print(name,min(start+8,len(tasks)),'/',len(tasks),flush=True)
    if trained and split=='eval':
        from probes import evaluate
        evaluate(model,adapter)
if __name__=='__main__':main()
