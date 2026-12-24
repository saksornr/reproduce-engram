"""Charge the cached first search and matter selection as if they were rerun."""
from config import *
from policy import inputs
from transformers import AutoTokenizer

def main():
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    result={}
    for i in TEST:
        draft=load(file('draft',i))
        _,prompts=inputs(tok,i)
        encoded=tok(prompts,add_special_tokens=False)['input_ids']
        p=sum(map(len,encoded))+draft['initial_usage'][0]+draft['plan_usage'][0]
        c=len(encoded)+draft['initial_usage'][1]+draft['plan_usage'][1]
        original=load(OLD_RUN/'answers/trained'/(i+'.json'))
        result[i]=dict(prompt=p,completion=c,old=original['trajectory_tokens'],residual=original['trajectory_tokens']-p-c)
        assert result[i]['residual']>0
    save(HERE/'budget.json',result)
if __name__=='__main__':main()

