"""Generate paired, rubric-blind first attempts and source-checked revised answers."""
import json,re,sys,time
from pathlib import Path
from vllm import SamplingParams
from vllm.lora.request import LoRARequest
from common import HERE,ROOT,STUDY,VERIFIER,OUTMODEL,DEV,TEST,OLD,FRESH,file,load,save,template,new_llm,usage,allowed,set_metrics
from policy import inputs

def wait(path):
    for _ in range(1500):
        if path.exists():return
        time.sleep(3)
    raise TimeoutError(path)

def select_threshold(scores):
    curves=[]
    for thresh in [-3,-2,-1,0,1,2,3,4,5,6,7,8]:
        values=[]
        for i,sl in scores.items():
            g=allowed(i,DEV)
            if g is not None:values.append(set_metrics([m for m,v in sl.items() if v>thresh],g))
        stats={k:sum(r[k] for r in values)/len(values) for k in values[0]}
        curves.append(dict(threshold=thresh,utility=stats['f1']+.35*stats['exact'],**stats))
    return max(curves,key=lambda x:(x['utility'],x['precision']))

def score_candidates(llm, tok, ids, adapter):
    yes, no = (tok.encode(s, add_special_tokens=False)[0] for s in ('Yes', 'No'))
    choices = SamplingParams(temperature=0, max_tokens=1, logprobs=2,
                             logprob_token_ids=[yes, no], allowed_token_ids=[yes, no])
    prompts, batches = [], []
    for task_id in ids:
        matters, task_prompts = inputs(tok, task_id)
        batches.append(matters)
        prompts.extend(task_prompts)
    outputs = iter(llm.generate(prompts, choices, lora_request=adapter, use_tqdm=False))
    scores, costs = {}, {}
    for task_id, matters in zip(ids, batches):
        answers = [next(outputs) for _ in matters]
        scores[task_id] = {}
        for matter, answer in zip(matters, answers):
            logprobs = answer.outputs[0].logprobs[0]
            scores[task_id][matter] = logprobs[yes].logprob - logprobs[no].logprob
        costs[task_id] = usage(answers)
    return scores, costs

def calibrate(llm, tok, adapter):
    scores = {}
    for start in range(0, len(DEV), 5):
        scores.update(score_candidates(llm, tok, DEV[start:start+5], adapter)[0])
    return select_threshold(scores)

def run(mode):
    assert mode in ('draft','frozen','trained')
    if mode=='trained':
        wait(HERE/'deployment-selection.json')
        wait(HERE/'selection.json');step=load(HERE/'selection.json')['selected']['step'];adapter_path=OUTMODEL/f'step-{step:02d}'
    else:adapter_path=VERIFIER
    llm=new_llm(mode!='draft');tok=llm.get_tokenizer()
    adapter=LoRARequest('list-verifier',1,str(adapter_path)) if mode!='draft' else None
    def generate(prompts,params,ad=None):
        return llm.generate(prompts,params,lora_request=ad,use_tqdm=False) if prompts else []
    if mode!='draft':
        for i in DEV:wait(file('expanded',i))
        fit=load(HERE/'deployment-selection.json')['selected'] if mode=='trained' else calibrate(llm,tok,adapter)
        threshold=fit['threshold'];save(HERE/(mode+'-threshold.json'),fit)
        print(mode,'fixed development threshold',fit,flush=True)
    dest=HERE/'answers'/mode;dest.mkdir(parents=True,exist_ok=True)
    summary_system=('Write the Answer section of a research memorandum from the supplied qualifying list and its source notes. '
                    'Directly answer the request, including requested counts, comparisons, values, status and distinctions. '
                    'Keep all factual claims grounded in the evidence. The qualifying list will be printed separately. '
                    'Provide the answer text without headings. Do not introduce additional matters.')
    for start in range(0,len(TEST),6):
        ids=[i for i in TEST[start:start+6] if not (dest/(i+'.json')).exists()]
        if not ids:continue
        for i in ids:
            wait(file('draft' if mode=='draft' else 'expanded',i))
        decisions,costs=score_candidates(llm,tok,ids,adapter) if mode!='draft' else ({},{})
        jobs=[];data={}
        for i in ids:
            first=load(file('draft',i));task=load(file('initial' if mode=='draft' else 'expanded',i))
            kept=first['draft'] if mode=='draft' else [m for m,v in decisions[i].items() if v>threshold]
            records=[r for r in task['rows'] if r['id'] in kept]
            data[i]=(task,records,first)
            for r in records:
                src='\n'.join(f"[{j}] {d['path']} | {d['quote'][:400]} | "+' '.join(d['passages'][:1])[:900] for j,d in enumerate(r['docs'],1))
                jobs.append((i,r,template(tok,'Read the supplied original documents for this candidate. Give the most relevant concrete finding for this request in at most 75 words. Cite the best original documents with [1], [2], etc. Give dates, amounts, status and exceptions when supported. State uncertainty when a condition lacks evidence.',task['question']+'\nCandidate '+r['id']+'\nMatter study note: '+r['note'][:550]+'\nSources:\n'+src)))
        reviews=generate([j[2] for j in jobs],SamplingParams(temperature=0,max_tokens=145));ledger={i:[] for i in ids};read_cost={i:[0,0] for i in ids}
        for (i,r,_),o in zip(jobs,reviews):
            review=o.outputs[0].text.strip();ds=r['docs']
            cites=list(dict.fromkeys(int(n)-1 for n in re.findall(r'\[(\d+)\]',review) if 1<=int(n)<=len(ds)))[:3]
            if not cites and ds:cites=[0]
            paths=[ds[j]['path'] for j in cites]
            line=f"- {r['id']} — "+' '.join(re.sub(r'\[\d+\]','',review).split())
            if paths:line+=' — '+'; '.join(paths)
            proof='\n'.join(ds[j]['quote'][:260]+' '+next(iter(ds[j]['passages']),'')[:340] for j in cites[:2])
            ledger[i].append((line,proof));u=usage([o]);read_cost[i][0]+=u[0];read_cost[i][1]+=u[1]
        asks=[]
        for i in ids:
            q=data[i][0]['question']
            material='\n'.join(line+'\n'+proof for line,proof in ledger[i]) or '(No supported matters were selected.)'
            # Preserve the ID/finding for every selected matter on unusually large lists.
            if len(tok.encode(material,add_special_tokens=False))>20000: material='\n'.join(line for line,_ in ledger[i])
            asks.append(template(tok,summary_system,q+'\n\nQualifying matters and evidence:\n'+material))
        completions=generate(asks,SamplingParams(temperature=0,max_tokens=1000))
        for i,o in zip(ids,completions):
            task,records,first=data[i];calls=[first['initial_usage'],read_cost[i],usage([o])]
            if mode!='draft':calls.extend([first['plan_usage'],costs[i]])
            pt,ct=map(sum,zip(*calls));section='\n'.join(line for line,_ in ledger[i]) or 'No qualifying matter was verified.'
            body=re.sub(r'^\s*#+\s*Answer\s*','',o.outputs[0].text,flags=re.I).strip()
            answer='## Qualifying matters\n'+section+'\n\n## Answer\n'+body
            save(dest/(i+'.json'),dict(task_id=i,model='list-correction-'+mode,answer=answer,
                selected=[r['id'] for r in records],candidates=[r['id'] for r in task['rows']],prompt_tokens=pt,completion_tokens=ct,trajectory_tokens=pt+ct))
        print(mode,start+len(ids),'/',len(TEST),flush=True)
    for cohort,group in [('historical',OLD),('fresh',FRESH)]:
        name='list-'+mode+'-'+cohort;d=ROOT/'runs'/name;d.mkdir(exist_ok=True)
        path=d/(name+'.eval.jsonl');tmp=path.with_suffix('.tmp')
        tmp.write_text(''.join((dest/(i+'.json')).read_text() for i in group));tmp.replace(path)
if __name__=='__main__':run(sys.argv[1])
