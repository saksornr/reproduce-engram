"""Proof candidates and student ranking prompts. No task rubrics are used for retrieval."""
import collections
import re
from pathlib import Path
from config import HERE, OLD_RUN, STUDY, file, load, rows, stable, template
from sources import Sources, original, span, terms

LETTERS='ABCDEFGHIJKL'
SYSTEM=('Which original source most directly proves a requested fact for this matter? Compare the actual '
        'terms, dates, execution and delivery status. Cite primary records for the particular question. '
        'Choose the letter of the strongest displayed evidence, or Z if none supports a requested fact. Reply with one letter.')

def excerpt(s,q,width=260):
    text=s['quote']; matches=list(re.finditer(r'\S+',text))
    if len(text)<=width or not matches:return s
    wanted=set(terms(q))
    best=(-1,0,0)
    for j in range(0,len(matches),5):
        a=matches[j].start();b=a
        for w in matches[j:]:
            if w.end()-a>width and b>a:break
            b=w.end()
        score=len(set(terms(text[a:b]))&wanted)
        if score>best[0]:best=(score,a,b)
    return span(s['path'],s['start']+best[1],s['start']+best[2])

def options(docs,q):
    return [dict(path=d['path'],name=d['name'],span=excerpt(d['spans'][0],q,235)) for d in docs]

def rank_prompt(tok,q,opts):
    listing='\n'.join(f"{k} {d['name']} | {d['span']['quote'][:155]}" for k,d in zip(LETTERS,opts))
    return template(tok,SYSTEM,q+'\n'+listing+'\nZ No supporting source')

def legacy_docs(lib,record):
    docs=[]
    for d in record['docs']:
        p=d['path']; ss=[];card=lib.card(p)
        if d['quote'][:400]:
            ss.append(span(p,card['start'],card['start']+len(d['quote'][:400])))
        if d['passages']:
            fragment=d['passages'][0][:900].strip()
            pattern=r'\s+'.join(re.escape(w) for w in fragment.split())
            hit=re.search(pattern,original(p)) if pattern else None
            if hit:ss.append(span(p,hit.start(),hit.end()))
        if ss:docs.append(dict(path=p,name=lib.docs[p][2],spans=ss,score=0))
    return docs

def prepare_task(lib,i):
    previous=load(file('expanded',i));draft=load(file('draft',i))
    q=previous['question']; search_text=previous['title']+' '+q+' '+' '.join(draft['queries'])
    # The frozen public-task interface supplies only its saved matter decisions.
    selected=load(OLD_RUN/'answers/trained'/(i+'.json'))['selected']
    by={r['id']:r for r in previous['rows']}
    recovered=[m for m in lib.global_matters(search_text) if m not in selected][:3]
    packet={}
    for m in selected+recovered:
        found=lib.retrieve(m,search_text)
        packet[m]=dict(new=found,old=legacy_docs(lib,by[m]) if m in by else [],in_shortlist=m in by)
    return dict(task_id=i,question=q,title=previous['title'],search=search_text,selected=selected,reopen=recovered,matters=packet)

def prepare():
    from config import TEST,save
    lib=Sources()
    for n,i in enumerate(TEST,1):
        dest=HERE/'packets'/(i+'.json')
        if not dest.exists():save(dest,prepare_task(lib,i))
        if n%10==0:print('retrieval',n,flush=True)
if __name__=='__main__':prepare()

