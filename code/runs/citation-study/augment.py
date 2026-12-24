"""The student selects a literal answer span and writes a question for that span."""
import collections
import json
import re
import time
from config import *
from sources import Sources
from evidence import options,span
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

def phrases(s):
    fragments=[p.strip(' ,.;:|') for p in re.split(r'[|;,:]|\s[–—]\s',s)]
    vals=[]
    for p in fragments:
        ws=p.split()
        if 2<=len(ws)<=16:vals.append(p)
        elif len(ws)>16:
            for offset in [0,len(ws)//2,len(ws)-8]:
                seq=ws[offset:offset+8]
                hit=re.search(r'\s+'.join(re.escape(w) for w in seq),s)
                if hit:vals.append(hit.group())
    vals+=re.findall(r'\b(?:[A-Z][\w-]+(?:\s+|$)){2,5}|\$[\d,.]+(?:\s+(?:million|billion))?|\b(?:19|20)\d{2}\b',s)
    return list(dict.fromkeys(p.strip() for p in vals if p.strip() in s and len(p.strip())>=4))[:6]
def main():
    lib=Sources();by=collections.defaultdict(list)
    for p in lib.docs:by[lib.docs[p][1]].append(p)
    selected=[p for m,ps in sorted(by.items()) for p in sorted(ps,key=lambda p:stable('alternate'+p))[:2]]
    model=engine();tok=model.get_tokenizer()
    schema={'type':'object','properties':{'answer_number':{'type':'integer','minimum':1,'maximum':6},'question':{'type':'string'}},'required':['answer_number','question'],'additionalProperties':False}
    gen=SamplingParams(temperature=0,max_tokens=120,structured_outputs=StructuredOutputsParams(json=schema))
    questions=[];cost=[0,0];outputs=[]
    for p in selected:
        card=lib.card(p);choices=phrases(card['quote'])
        if not choices:continue
        prompt=template(tok,'Choose a short answer from the numbered phrases. Write a standalone factual question for which that phrase is the answer, using the passage. Omit the answer itself, matter IDs and filenames from the question.',card['quote']+'\n'+'\n'.join(f'{j}. {s}' for j,s in enumerate(choices,1)))
        questions.append((p,card,choices,prompt))
    for off in range(0,len(questions),64):
        group=questions[off:off+64];rs=model.generate([t[3] for t in group],gen,use_tqdm=False)
        u=usage(rs);cost=[a+b for a,b in zip(cost,u)]
        for (p,s,choices,_),r in zip(group,rs):
            try:
                ob=json.loads(r.outputs[0].text);j=ob['answer_number'];q=ob['question'].strip()
                if not 1<=j<=len(choices) or len(q)<15:continue
                a=choices[j-1]
            except (KeyError,ValueError,TypeError):continue
            if a.lower() in q.lower() or re.search(r'\d{4}-\d{5}|\.(docx|xlsx|eml|pptx|md)\b',q,re.I):continue
            pos=s['start']+s['quote'].index(a);left=max(s['start'],pos-35)
            proof=span(p,left,min(s['end'],max(pos+len(a),left+150)))
            m=lib.docs[p][1];ds=lib.retrieve(m,q,5);ds=[d for d in ds if d['path']!=p][:3]
            ds.append(dict(path=p,name=lib.docs[p][2],spans=[proof]));ds.sort(key=lambda d:stable(q+d['path']))
            opts=options(ds,q)
            outputs.append(dict(source='self-'+str(stable(q+p)),matter=m,question=q,options=opts,keys=[p],criteria=[],origin='self-study',answer=a,fold=-1))
    checked=[]
    for off in range(0,len(outputs),64):
        part=outputs[off:off+64];prompts=[]
        for t in part:
            for d in t['options']:
                prompts.append(template(tok,'Does this source answer the question with the proposed answer? Check the relationship. Reply Yes, No, or Unclear.',t['question']+'\nProposed answer: '+t['answer']+'\n'+d['span']['quote'][:155]))
        rs=model.generate(prompts,SamplingParams(temperature=0,max_tokens=4),use_tqdm=False)
        u=usage(rs);cost=[a+b for a,b in zip(cost,u)];it=iter(rs)
        for t in part:
            t['positive']=[];t['negative']=[]
            for d in t['options']:
                verdict=next(it).outputs[0].text.strip().lower()
                if verdict.startswith('yes') and t['answer'].lower() in d['span']['quote'][:155].lower():t['positive'].append(d['path'])
                elif verdict.startswith('no') and d['path'] not in t['keys']:t['negative'].append(d['path'])
            if t['keys'][0] in t['positive'] and t['negative']:checked.append(t)
        print('verified additional exercises',off+len(part),len(checked),flush=True)
    if len(checked)<30:raise ValueError('Too few grounded exercises')
    write_rows(HERE/'extra-practice.jsonl',checked)
    save(HERE/'extra-study-cost.json',dict(attempted=len(questions),proposed=len(outputs),accepted=len(checked),tokens=cost))
if __name__=='__main__':main()

