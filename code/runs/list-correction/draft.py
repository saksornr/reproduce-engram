"""Build first lists and let the student propose new searches after inspecting them."""
import re,time,sys
from common import HERE,STUDY,VERIFIER,TRAIN,DEV,TEST,file,load,save,training_ids,allowed,set_metrics,new_llm,template,usage
from vllm import SamplingParams
from vllm.lora.request import LoRARequest
SYSTEM='Read the request and the original evidence about this single candidate. Are all requested qualifying conditions supported by the evidence? Check actual status, dates, terms and role. A shared topic or a proposed transaction alone is insufficient. Answer Yes or No.'

def evidence(r):
    texts=[]
    for d in r['docs'][:4]:
        passage=next(iter(d['passages']),'')
        texts.append(d['path']+' | '+d['quote'][:360]+' | '+passage[:530])
    return '\n'.join(texts)

def main():
    sets={'train':training_ids(),'dev':DEV,'test':TEST}
    subset=sum((sets[s] for s in sys.argv[1:]),[])
    llm=new_llm(True);tok=llm.get_tokenizer();labels=[tok.encode(s,add_special_tokens=False)[0] for s in ['Yes','No']]
    params=SamplingParams(temperature=0,max_tokens=1,logprobs=2,logprob_token_ids=labels,allowed_token_ids=labels)
    adapter=LoRARequest('original-verifier',1,str(VERIFIER))
    for off in range(0,len(subset),7):
        ts=[i for i in subset[off:off+7] if not file('draft',i).exists()]
        if not ts:continue
        for i in ts:
            for _ in range(400):
                if file('initial',i).exists():break
                time.sleep(3)
        tasks=[load(file('initial',i)) for i in ts];prompts=[]
        for t in tasks:
            for r in t['rows']:
                prompts.append(template(tok,SYSTEM,'Request: '+t['question']+'\nCandidate: '+r['id']+'\nWiki page: '+r['note']+'\nOriginal document excerpts:\n'+evidence(r)))
        resp=iter(llm.generate(prompts,params,lora_request=adapter,use_tqdm=False)); results=[]; plans=[]
        for t in tasks:
            answers=[next(resp) for r in t['rows']]; scores={}
            for r,a in zip(t['rows'],answers):
                lp=a.outputs[0].logprobs[0];scores[r['id']]=lp[labels[0]].logprob-lp[labels[1]].logprob
            draft=[m for m,v in scores.items() if v>4]
            public='Current draft: '+(', '.join(draft) or 'empty')+'\nLeading matters from the first search:\n'+'\n'.join(r['id']+' '+r['note'][:195] for r in t['rows'][:6])
            coach=''
            if t['id'] in TRAIN:
                m=set_metrics(draft,allowed(t['id'],TRAIN));coach=f"\nPractice feedback: {m['missing']} required matters are missing and {m['extra']} current entries are unsupported."
            plans.append(template(tok,'You are revising a firm research list. Write exactly three short search phrases on separate lines. Search for decisive original file types, legal wording and alternative terminology that could uncover missed matters or disqualify a false match. Omit matter IDs and explanations.',t['question']+'\n'+public+coach))
            results.append(dict(id=t['id'],draft=draft,initial_scores=scores,initial_usage=usage(answers),coached=bool(coach)))
        outputs=llm.generate(plans,SamplingParams(temperature=0,max_tokens=110),use_tqdm=False)
        for r,a,t in zip(results,outputs,tasks):
            raw=a.outputs[0].text
            qs=[re.sub(r'^[\s#*\-\d.)]+','',s).strip()[:160] for s in raw.splitlines() if s.strip()]
            r['queries']=[s for s in qs if len(s)>3][:3] or [t['title']+' signed executed closing evidence']
            r['search_plan']=raw;r['plan_usage']=usage([a]);save(file('draft',r['id']),r)
        print('drafted',off+len(ts),'of',len(subset),flush=True)
if __name__=='__main__':main()
