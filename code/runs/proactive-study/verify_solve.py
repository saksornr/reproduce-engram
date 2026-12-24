"""Apply a development-calibrated verifier to the already-paid source-card reads."""
import json,statistics as st,time
from pathlib import Path
from vllm import LLM,SamplingParams
from vllm.lora.request import LoRARequest
from evidence import OUT,ROOT
from prepare import ids
from engram_repro.grade.rules import classify,asserted_ids
from verify_model import messages

def material(c):
    return '\n'.join(f'[{i}] {p} | {s}' for i,(p,s) in enumerate(c['docs'].items(),1))
def score_set(selected,gold):
    tp=len(selected&gold)
    return (tp/len(selected) if selected else float(not gold),tp/len(gold) if gold else float(not selected),2*tp/(len(selected)+len(gold)) if selected or gold else 1.)

def main():
    model=LLM(model=str(ROOT/'checkpoints/proactive-study-midpoint'),language_model_only=True,enable_lora=True,max_lora_rank=8,
              max_model_len=22528,max_num_seqs=40,kv_cache_memory_bytes=4294967296,gpu_memory_utilization=.35,seed=37)
    tok=model.get_tokenizer(); no,yes=[tok.encode(x,add_special_tokens=False)[0] for x in ['No','Yes']]
    adapt=LoRARequest('verify',1,str(ROOT/'checkpoints/proactive-study-verifier'))
    def generate(msgs,params,lora=None):
        prompts=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False) for m in msgs]
        return model.generate(prompts,params,lora_request=lora,use_tqdm=False)
    def predictions(rs):
        pairs=[(r,c) for r in rs for c in r['candidates'] if 'review' in c]
        asks=[messages('Request: '+r['messages'][-1]['content'].split('\n\n')[0]+'\nCandidate: '+c['matter']+'\nWiki page: '+c['note']+'\nOriginal document excerpts:\n'+material(c)) for r,c in pairs]
        resp=generate(asks,SamplingParams(temperature=0,max_tokens=1,logprobs=2,logprob_token_ids=[yes,no],allowed_token_ids=[yes,no]),adapt)
        for (r,c),a in zip(pairs,resp):
            lp=a.outputs[0].logprobs[0];c['verification']=lp[yes].logprob-lp[no].logprob;c['verify_usage']=[len(a.prompt_token_ids),len(a.outputs[0].token_ids)]
    dev=list(map(json.loads,(ROOT/'runs/proactive-cards-dev/proactive-cards-dev.eval.jsonl').open()))
    assert set(r['task_id'] for r in dev)==set(ids('dev'));predictions(dev)
    thresholds=[-3,-2,-1,0,1,2,3,4,5,6,7]
    curves={};baseline=[]
    for threshold in thresholds:
        vals=[]
        for r in dev:
            t=json.loads((ROOT/'data/tasks'/r['task_id']/'task.json').read_text())
            gold=next((k.allow for c in t['criteria'] if (k:=classify(c)) and k.kind=='precision'),None)
            if not gold:continue
            selected={c['matter'] for c in r['candidates'] if c.get('verification',-100)>threshold}
            vals.append(score_set(selected,gold))
            if threshold==thresholds[0]:baseline.append(score_set(asserted_ids(r['answer']),gold))
        curves[threshold]=list(map(st.mean,zip(*vals)))
    # Fix the threshold before reading evaluation predictions. Prefer precision in a tie.
    threshold=max(thresholds,key=lambda k:(curves[k][2],curves[k][0]))
    base=list(map(st.mean,zip(*baseline)));chosen=curves[threshold]
    gate=chosen[0]>=base[0]+.05 and chosen[2]>base[2]
    (OUT/'verification-gate.json').write_text(json.dumps(dict(threshold=threshold,curve=curves,baseline=base,selected=chosen,pass_gate=gate,development_tasks=len(baseline)),indent=2))
    print('development gate',gate,base,chosen,threshold,flush=True)
    if not gate:return
    run=ROOT/'runs/proactive-verified';run.mkdir(exist_ok=True)
    path=run/'proactive-verified.eval.jsonl'
    source=ROOT/'runs/proactive-cards/proactive-cards.eval.jsonl'
    done={r['task_id'] for r in map(json.loads,path.open())} if path.exists() else set()
    for _ in range(900):
        if len(done)==80:break
        with source.open() if source.exists() else open('/dev/null') as f:
            incoming=[json.loads(s) for s in f if s.endswith('\n')]
        pending=[r for r in incoming if r['task_id'] not in done][:6]
        if not pending:
            time.sleep(5);continue
        predictions(pending);msgs=[];kept=[]
        for r in pending:
            question=r['messages'][-1]['content'].split('\n\n')[0]
            keep=[c for c in r['candidates'] if c.get('verification',-100)>threshold];kept.append(keep)
            evidence=[]
            for c in keep:
                ds=list(c['docs'].items());ps=c.get('cited') or [0]
                evidence.append(c['matter']+' — '+c['review']+'\n'+'\n'.join(f'{ds[i][0]} | {ds[i][1][:530]}' for i in ps[:2] if i<len(ds)))
            msgs.append([dict(role='system',content='Write a concise final legal research memorandum. Use ## Qualifying matters with one bullet per supported ID and a specific filename, then ## Answer with the requested analysis, counts and facts. Only include a matter whose evidence satisfies the question. If the material is insufficient, state what can be verified.'),dict(role='user',content=question+'\n\nEvidence checked against all required conditions:\n'+'\n\n'.join(evidence))])
        for r,m,keep,a in zip(pending,msgs,kept,generate(msgs,SamplingParams(temperature=0,max_tokens=1900))):
            # The card system's synthesis was cached for the paired comparison and is not used here.
            calls=[v for c in r['candidates'] for k,v in c.items() if k in ('read_usage','skim_usage','verify_usage')]
            calls.append([len(a.prompt_token_ids),len(a.outputs[0].token_ids)])
            inp,out=map(sum,zip(*calls));answer=a.outputs[0].text;sel=asserted_ids(answer);sources=[]
            for c in keep:
                docs=list(c['docs'])
                if c['matter'] in sel and not any(Path(s).stem.lower() in answer.lower() for s in docs):
                    links=[docs[i] for i in c.get('cited',[])[:2] if i<len(docs)]
                    if links:sources.append(c['matter']+' — '+', '.join(links))
            if sources:answer+='\n\nSource documents\n'+'\n'.join(sources)
            rec=dict(r,model='proactive-verified',messages=m,answer=answer,prompt_tokens=inp,completion_tokens=out,trajectory_tokens=inp+out,finish_reason=a.outputs[0].finish_reason)
            with path.open('a') as stream:stream.write(json.dumps(rec)+'\n')
            done.add(r['task_id'])
        print('verified',len(done),'/80',flush=True)
    assert done==set(ids('eval'))
if __name__=='__main__':main()
