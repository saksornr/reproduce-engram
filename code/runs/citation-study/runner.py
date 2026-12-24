"""Batched student calls with a hard token ledger and content-addressed replay."""
import collections
import hashlib
import json
from config import HERE, load, save, template
from evidence import LETTERS
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from vllm.lora.request import LoRARequest

def fields(properties):
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)
def items(schema,n):
    return dict(type='array',items=schema,maxItems=n)
PROOF=fields(dict(findings=items(fields(dict(source=dict(type='integer',minimum=1,maximum=12),
                                           claim=dict(type='string'))),2)))
MEMO=fields(dict(answer=items(fields(dict(evidence=items(dict(type='integer',minimum=1),4),
                                          claim=dict(type='string'))),4)))

class Calls:
    def __init__(self,model):
        self.model=model;self.tok=model.get_tokenizer();self.adapters={}
        self.params={}
        for name,symbols in [('rank',list(LETTERS)+['Z']),('binary',['No','Yes'])]:
            ids=[self.tok.encode(s,add_special_tokens=False)[0] for s in symbols]
            self.params[name]=(SamplingParams(temperature=0,max_tokens=1,logprobs=len(ids),allowed_token_ids=ids,logprob_token_ids=ids),ids)
        pick=fields(dict(sources=items(dict(type='integer',minimum=1,maximum=12),3)))
        for name,schema,n in [('proof',PROOF,180),('memo',MEMO,320),('pick',pick,36)]:
            self.params[name]=(SamplingParams(temperature=0,max_tokens=n,structured_outputs=StructuredOutputsParams(json=schema)),None)
    def adapter(self,path):
        if path is None:return None
        path=str(path)
        if path not in self.adapters:self.adapters[path]=LoRARequest('evidence-'+str(len(self.adapters)+1),len(self.adapters)+1,path)
        return self.adapters[path]
    def run(self,jobs,kind,adapter=None,reserve=0):
        params,ids=self.params[kind]; pending=[];replayed=[];answers=[None]*len(jobs)
        for j,(account,prompt) in enumerate(jobs):
            key=hashlib.sha256(json.dumps(['v1',kind,str(adapter),prompt]).encode()).hexdigest()
            file=HERE/'calls'/key[:2]/(key+'.json')
            cached=load(file) if file.exists() else None
            pt=cached['pt'] if cached else len(self.tok.encode(prompt,add_special_tokens=False))
            debit=pt+params.max_tokens
            if debit+reserve>account['remaining']:
                account['skips'][kind]+=1;continue
            account['remaining']-=debit
            if cached:
                replayed.append((j,account,cached));continue
            pending.append((j,account,prompt,file,pt))
        for j,account,cached in replayed:
            account['remaining']+=params.max_tokens-cached['ct']
            account['pt']+=cached['pt'];account['ct']+=cached['ct'];answers[j]=cached['value']
        if pending:
            outs=self.model.generate([x[2] for x in pending],params,lora_request=self.adapter(adapter),use_tqdm=False)
            for (j,account,prompt,file,pt),o in zip(pending,outs):
                op=o.outputs[0];actual=len(o.prompt_token_ids);ct=len(op.token_ids)
                if actual!=pt:raise ValueError(('token accounting',actual,pt))
                if ids:value=[op.logprobs[0][i].logprob for i in ids]
                else:
                    try:value=json.loads(op.text)
                    except (ValueError,TypeError):value={}
                save(file,dict(value=value,pt=pt,ct=ct))
                account['pt']+=pt;account['ct']+=ct;account['remaining']+=params.max_tokens-ct
                answers[j]=value
        return answers

