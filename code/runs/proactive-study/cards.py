"""Let the 4B select an exact, source-addressable study sentence from every file."""
import json
import re
from collections import Counter
from pathlib import Path
from vllm import LLM,SamplingParams
from evidence import ROOT,OUT,WORK

def choices(path):
    lines=path.read_text(errors='replace').splitlines()
    pieces=[]
    for line,s in enumerate(lines[2:],3):
        if len(s.strip())<45:continue
        for text in re.split(r'(?<=[.!?])\s+(?=[A-Z\"(])',s):
            text=text.strip()
            if len(text)<45:continue
            text=text[:570]
            if re.search('attorney.work.product|privileged.and.confidential|this (?:e-?mail|communication) is intended',text,re.I):continue
            points=2*bool(re.search(r'\b(?:concluded|executed|agreed|approved|closed|denied|withdrawn|terminated|settled|requires?|shall|must|effective|obtained|recommend|condition|outstanding|outcome|opinion|found|held|final|remains|completed)\b',text,re.I))
            points+=bool(re.search(r'[$%]|\d[\d,]*(?:\.\d+)?\s*(?:million|billion|percent|days|months|years)',text,re.I))+min(len(text),210)/250
            pieces.append((line,text,points))
    if not pieces:
        return [(i+1,s[:570]) for i,s in enumerate(lines) if s.strip()][:1]
    # Include the subject plus high-information sentences from separate sections.
    pool=[]
    subj=next((p for p in pieces if re.match(r'^[\s*]*(?:re|subject)\s*:',p[1],re.I)),None)
    if subj:pool.append(subj)
    for i in range(6):
        block=pieces[i*len(pieces)//6:(i+1)*len(pieces)//6]
        if block:pool.append(max(block,key=lambda p:p[2]))
    return list(dict.fromkeys((n,t) for n,t,_ in sorted(pool)))[:7]

def main():
    path=OUT/'verified-cards.jsonl'
    done={r['path'] for r in map(json.loads,path.open())} if path.exists() else set()
    files=[f for f in sorted(WORK.glob('matters/*/**/*.md')) if str(f.relative_to(WORK)) not in done]
    model=LLM(model=str(ROOT/'checkpoints/proactive-study-midpoint'),language_model_only=True,max_model_len=4096,
              max_num_seqs=96,kv_cache_memory_bytes=4294967296,gpu_memory_utilization=.34,seed=23)
    tok=model.get_tokenizer()
    numbers=[tok.encode(str(i),add_special_tokens=False)[0] for i in range(1,8)]
    assert [tok.decode([t]) for t in numbers]==list('1234567')
    for off in range(0,len(files),384):
        meta=[]; prompts=[]
        for f in files[off:off+384]:
            options=choices(f)
            if not options:raise ValueError(str(f))
            rel=str(f.relative_to(WORK))
            prompt='Study this document before any question arrives. Which numbered sentence gives the most distinctive, substantive information about the outcome, actual terms or open question? Prefer evidence over boilerplate or a subject heading. Choose one number.\nDocument: '+rel+'\n'+'\n'.join(f'{i}. {s}' for i,(n,s) in enumerate(options,1))
            prompts.append(tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,enable_thinking=False,add_generation_prompt=True))
            meta.append((rel,options))
        # Vary the permitted numbers by document so every selection resolves to a source.
        params=[SamplingParams(temperature=0,max_tokens=1,allowed_token_ids=numbers[:len(opts)]) for _,opts in meta]
        answers=model.generate(prompts,params,use_tqdm=False)
        with path.open('a') as out:
            for (rel,opts),a in zip(meta,answers):
                n,s=opts[int(a.outputs[0].text)-1]
                out.write(json.dumps(dict(path=rel,matter=Path(rel).parts[1],line=n,quote=s,input_tokens=len(a.prompt_token_ids),output_tokens=1))+'\n')
        print('verified cards',min(off+384,len(files)),'/',len(files),flush=True)
    records=list(map(json.loads,path.open()))
    if len(records)!=9288 or len({r['path'] for r in records})!=9288:raise ValueError('Incomplete card set')
    for r in records:
        if r['quote'] not in (WORK/r['path']).read_text(errors='replace').splitlines()[r['line']-1]:raise ValueError(r['path'])
    (OUT/'cards-ready.json').write_text(json.dumps(dict(cards=len(records),tokens=sum(r['input_tokens']+1 for r in records))))
if __name__=='__main__':main()
