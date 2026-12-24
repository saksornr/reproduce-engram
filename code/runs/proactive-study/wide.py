"""Skim broadly, read closely, and compose with one teacher-free 4B checkpoint."""
import json, re, sys
from collections import defaultdict
from pathlib import Path
from vllm import LLM, SamplingParams
from evidence import OUT,ROOT
from prepare import ids
from engram_repro.grade.rules import asserted_ids

def main(split,model=None,notebook="wide"):
    name='proactive-'+notebook+('-dev' if split=='dev' else '')
    run=ROOT/'runs'/name;run.mkdir(exist_ok=True)
    file=run/(name+'.eval.jsonl')
    seen={r['task_id'] for r in map(json.loads,file.open())} if file.exists() else set()
    todo=[i for i in ids(split) if i not in seen]
    if not todo:return model
    model=model or LLM(model=str(ROOT/'checkpoints/proactive-study-midpoint'), language_model_only=True,
              max_model_len=24576,max_num_seqs=48,kv_cache_memory_bytes=6442450944,gpu_memory_utilization=.36,seed=23)
    tok=model.get_tokenizer()
    yes,no=[tok.encode(word,add_special_tokens=False)[0] for word in ['Yes','No']]
    assert [tok.decode([t]) for t in [yes,no]]==['Yes','No']
    def call(msgs,params):
        prompts=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False) for m in msgs]
        return model.generate(prompts,params,use_tqdm=False)
    def msg(s,u):return [dict(role='system',content=s),dict(role='user',content=u)]
    def count(a): return [len(a.prompt_token_ids),len(a.outputs[0].token_ids)]
    for offset in range(0,len(todo),5):
        ts=[json.loads((OUT/'packets'/(notebook+'-'+split)/(tid+'.json')).read_text()) for tid in todo[offset:offset+5]]
        candidates=[(t,c) for t in ts for c in t['candidates']]
        ask=[]
        for t,c in candidates:
            files=list(c['docs'].items())[:4]; summary=c['note'][:650]
            excerpt=files[0][1][:520] if files else ''
            ask.append(msg('Screen a possible precedent for further research. Is there specific evidence that this matter could satisfy the request? Answer Yes or No.',
                t['question']+'\nMatter '+c['matter']+'\nStudent wiki: '+summary+'\nDocuments: '+', '.join(Path(p).name for p,_ in files)+'\nExcerpt: '+excerpt))
        resp=call(ask,SamplingParams(temperature=0,max_tokens=1,logprobs=2,logprob_token_ids=[yes,no],allowed_token_ids=[yes,no]))
        for rank,((t,c),a) in enumerate(zip(candidates,resp)):
            lp=a.outputs[0].logprobs[0]; c['score']=lp[yes].logprob-lp[no].logprob; c['skim_usage']=count(a)
        selected=[]
        for t in ts:
            cs=t['candidates']; order=sorted(enumerate(cs),key=lambda x:x[1]['score']-.035*x[0],reverse=True)
            # Keep the best lexical leads as insurance against confident early screening.
            idx=set(range(min(4,len(cs))))|{j for j,_ in order[:14]}
            for j,_ in order:
                if len(idx)>=18:break
                idx.add(j)
            selected.extend((t,c) for j,c in enumerate(cs) if j in idx)
        asks=[]
        for t,c in selected:
            records='\n'.join(f'[{i}] {p} | {v}' for i,(p,v) in enumerate(c['docs'].items(),1))
            asks.append(msg('Evaluate this single candidate for the requested legal research. Start INCLUDE or EXCLUDE. Check every condition independently, including final versus proposed and facts in any requested comparison. Give decisive amounts or dates, the source numbers [n], and a short direct quotation from the most useful document. Never use a fact from a different client.',t['question']+'\nMatter '+c['matter']+'\nWiki: '+c['note']+'\nEvidence:\n'+records))
        for (t,c),a in zip(selected,call(asks,SamplingParams(temperature=0,max_tokens=260))):
            c['review']=a.outputs[0].text;c['read_usage']=count(a)
            docs=list(c['docs'].items())
            nums=[int(z)-1 for z in re.findall(r'\[(\d+)\]',c['review']) if 1<=int(z)<=len(docs)]
            c['cited']=list(dict.fromkeys(nums+[0,1]))[:3] if docs else []
        synth=[]
        for t in ts:
            material=[]
            for c in t['candidates']:
                if 'review' not in c:continue
                docs=list(c['docs'].items())
                material.append(c['matter']+' | '+c['review']+'\n'+'\n'.join(f'[{i+1}] {docs[i][0]} | {docs[i][1][:420]}' for i in c['cited'] if i<len(docs)))
            synth.append(msg('You are completing a firm research memorandum. Write ## Qualifying matters with one bullet per supported ID, specific supporting filenames and a concise reason. Under ## Answer, address the requested analysis, counts, comparisons, dates or contractual thresholds. Judge each record on its own evidence. A preliminary review can be wrong. Omit speculative candidates. Provide as many individually supported qualifying matters as the question requests.',t['question']+'\n\n'+'\n\n'.join(material)))
        for t,pm,a in zip(ts,synth,call(synth,SamplingParams(temperature=0,max_tokens=2200))):
            answer=a.outputs[0].text; accepted=asserted_ids(answer)
            # Preserve a source locator on every asserted matter when the writer drops filenames.
            byid={c['matter']:c for c in t['candidates'] if 'review' in c}
            sources=[]
            for m in sorted(accepted & byid.keys()):
                c=byid[m]; docs=list(c['docs'])
                if docs and not any(Path(p).stem.lower() in answer.lower() for p in docs):
                    sources.append(m+' — '+', '.join(docs[i] for i in c['cited'][:2] if i<len(docs)))
            if sources:answer+='\n\nSource documents\n'+'\n'.join(sources)
            usage=[count(a)]+[c['skim_usage'] for c in t['candidates']]+[c['read_usage'] for c in byid.values()]
            inp,out=map(sum,zip(*usage))
            result=dict(task_id=t['task_id'],model=name,answer=answer,messages=pm,candidates=t['candidates'],prompt_tokens=inp,completion_tokens=out,trajectory_tokens=inp+out,finish_reason=a.outputs[0].finish_reason)
            with file.open('a') as f:f.write(json.dumps(result)+'\n')
        print(name,min(offset+5,len(todo)),'/',len(todo),flush=True)

    return model

if __name__=='__main__':
    notebook=sys.argv[2] if len(sys.argv)>2 else 'wide'
    model=main(sys.argv[1],notebook=notebook)
    if sys.argv[1]=='dev' and model is not None:main('eval',model,notebook)
