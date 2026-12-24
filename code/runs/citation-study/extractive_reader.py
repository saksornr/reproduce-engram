"""Development-driven comparison: retain a source's complete clause and its qualifications."""
import collections
import math
import re
from config import template
from sources import original,span,terms,valid

def sentences(doc,q):
    raw=original(doc['path']);words=set(terms(q));candidates=[]
    # Include entire sentences or table rows. Search the full selected document
    # including operative text, rather than cutting a partial quote mid-clause.
    for match in re.finditer(r'[^\n]+',raw):
        line=match.group()
        if match.start()==0 or line.startswith('matter:'):continue
        for piece in re.finditer(r'.+?(?:[.!?](?=\s+[A-Z*(])|$)',line):
            a,b=piece.span()
            while a<b and line[a].isspace():a+=1
            while b>a and line[b-1].isspace():b-=1
            if not 40<=b-a<=680:continue
            text=line[a:b];ws=set(terms(text));overlap=ws&words
            # Prefer specific original wording, and distinguish the requested
            # operative condition from a possible, future, or negated event.
            quality=sum(1+min(len(w),10)/9 for w in overlap)/max(1,len(ws))**.3
            if any(s['start']<=match.start()+a<s['end'] for s in doc['spans']):quality+=.9
            if match.start()<1800:quality+=.35
            if re.search('attorney.work.product|privileged and confidential',text,re.I):quality-=2
            candidates.append((quality,match.start()+a,match.start()+b,ws))
    found=[]
    for _,a,b,w in sorted(candidates,key=lambda x:(-x[0],x[1])):
        if not w or any(len(w&v)/len(w|v)>.7 for v,_ in found):continue
        found.append((w,span(doc['path'],a,b)))
        if len(found)==3:break
    return [dict(name=doc['name'],span=s) for _,s in found]

def quoted_reviews(calls,cases):
    jobs=[]
    for c in cases:
        q=c['task']['question'];refs=[]
        for d in c['ranked'][:3]:refs.extend(sentences(d,q))
        c['refs']=refs;c.setdefault('read_paths',[]).extend(r['span']['path'] for r in refs)
        listing='\n'.join(f"[{j}] {r['name']} | {r['span']['quote']}" for j,r in enumerate(refs,1))
        jobs.append((c['a'],template(calls.tok,'You are locating primary evidence for a legal research request. Select up to three numbered sentences that would be useful to quote, including relevant exceptions and documentary proof of actions. Prefer a decisive operative clause or delivery record. Select one sentence per file. If there is no responsive evidence return an empty sources array.',q+'\nMatter '+c['m']+'\n'+listing)))
    pending=[];checks=[]
    for c,value in zip(cases,calls.run(jobs,'pick',reserve=450)):
        used=set()
        for j in (value or {}).get('sources',[]):
            if not 1<=j<=len(c['refs']):continue
            r=c['refs'][j-1];p=r['span']['path']
            if p in used:continue
            used.add(p);pending.append((c,r))
            checks.append((c['a'],template(calls.tok,'Is this original sentence relevant evidence for at least one specific fact or proof document requested? Consider date, status, action, and role. Relevant exceptions count. A shared topic alone does not. Answer Yes or No.',
                    c['task']['question']+'\nDocument: '+r['name']+'\n'+r['span']['quote'])))
    for (c,r),v in zip(pending,calls.run(checks,'binary',reserve=300)):
        if v and v[1]>v[0]:
            assert valid(r['span'],c['m'])
            c['facts'].append(dict(matter=c['m'],claim='The record states “'+r['span']['quote']+'”.',**r))

