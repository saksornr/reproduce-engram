"""Write and check student exercises using only the pre-question document cards."""
import collections
import re
from pathlib import Path
from config import HERE, STUDY, engine, rows, stable, template, usage, write_rows
from vllm import SamplingParams

def main():
    out=HERE/'exercises.jsonl'
    if out.exists():return
    cards=rows(STUDY/'verified-cards.jsonl')
    groups=collections.defaultdict(list)
    for c in cards:groups[c['matter']].append(c)
    picked=[]
    for m,opts in sorted(groups.items()):
        ordered=sorted(opts,key=lambda c:stable(c['path']))
        picked.extend(ordered[:3])
    model=engine();tok=model.get_tokenizer()
    def ask(system,qs,tokens):
        prompts=[template(tok,system,q) for q in qs]
        return model.generate(prompts,SamplingParams(temperature=0,max_tokens=tokens),use_tqdm=False)
    valid=[];cost=[0,0]
    for off in range(0,len(picked),64):
        group=picked[off:off+64]
        resp=ask('Write a specific question about a transaction, event, date, amount, obligation or status that this excerpt answers. Do not mention IDs, filenames or locations. Return two lines: QUESTION: a question, then ANSWER: a short exact quotation copied from the excerpt (3–20 words).',[c['quote'] for c in group],125)
        u=usage(resp);cost=[a+b for a,b in zip(cost,u)];proposals=[]
        for c,o in zip(group,resp):
            raw=o.outputs[0].text
            fields=re.search(r'QUESTION:\s*(.*?)\s*\n+\s*(?:\*{0,2})ANSWER:\s*(.+)',raw,re.I|re.S)
            if not fields:continue
            q,a=(s.strip(' \n\t*"“”') for s in fields.groups())
            if not 2<=len(a.split())<=28 or a not in c['quote'] or re.search(r'\d{4}-\d{5}|\.(docx|xlsx|eml|pptx|md)\b',q,re.I):continue
            if Path(c['path']).stem.lower() in q.lower():continue
            proposals.append(dict(question=q,answer=a,path=c['path'],matter=c['matter'],quote=c['quote'],line=c['line']))
        if proposals:
            res=ask('Does the quoted source answer this question with the supplied answer? Check the relation and factual details. Answer only YES or NO.',
                    [p['question']+'\nAnswer: '+p['answer']+'\nSource: '+p['quote'] for p in proposals],4)
            u=usage(res);cost=[a+b for a,b in zip(cost,u)]
            valid.extend(p for p,o in zip(proposals,res) if o.outputs[0].text.strip().upper().startswith('YES'))
        print('exercises',off+len(group),len(valid),flush=True)
    if not valid:raise RuntimeError('No supported exercises')
    write_rows(out,valid)
    from config import save
    save(HERE/'study-cost.json',dict(attempted=len(picked),accepted=len(valid),tokens=cost))
if __name__=='__main__':main()

