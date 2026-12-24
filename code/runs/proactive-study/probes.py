"""Run the frozen closed-book checks against the new adapter without notes."""
import json
from vllm import SamplingParams
from engram_repro.env.prompts import CLOSED_BOOK_PROMPT
from evidence import ROOT,OUT

def evaluate(model,adapter,dest=None):
    tok=model.get_tokenizer()
    rows=[]
    for file in ('probes.jsonl','fig7.jsonl'):
        rows.extend(map(json.loads,(ROOT/'artifacts/ch-runs/agents'/file).open()))
    for typ in ['yesno','list','fig7']:
        grp=[r for r in rows if r['type']==typ]
        for off in range(0,len(grp),256):
            sub=grp[off:off+256]
            prompts=[tok.apply_chat_template([dict(role='system',content=CLOSED_BOOK_PROMPT),dict(role='user',content=r['question'])],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in sub]
            ans=model.generate(prompts,SamplingParams(temperature=.7,top_p=.8,top_k=20,max_tokens=128 if typ=='yesno' else 1024),lora_request=adapter,use_tqdm=False)
            for r,a in zip(sub,ans):r['response']=a.outputs[0].text
        print('Closed-book',typ,len(grp),flush=True)
    dest=OUT/'closed-book.jsonl' if dest is None else dest
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows));tmp.replace(dest)
