"""Create same-claim contrast sets from original records, without reading task rubrics."""
from collections import Counter
from pathlib import Path
import re

from config import HERE, ROOT, STUDY, rows, save, stable, template, write_rows
from sources import original, span


BASE_4B = ROOT/'checkpoints/base-qwen35'
OUT = ROOT/'checkpoints/near-miss-verifier'
DATA = HERE/'near-miss'
CHOICES = 'ABC'
INSTRUCTION = (
    'Use only the numbered source excerpts. Evaluate the exact claim for the same event and party. '
    'A means supported, B means contradicted, C means unknown. A draft, intent, deadline, similar '
    'transaction, or silence is insufficient to prove an executed or completed event. '
    'Respect negation, dates, numbers, exceptions, and later changes. Reply with one letter.'
)

# Each expression refers to a locally unique value or an explicitly stated
# disposition. Both factual directions occur in the practice set.
STATUSES = [
    ('execution',r'\b(?:was|were|has been|had been) executed\b',r'\b(?:was|were|has been|had been) not executed\b'),
    ('signature',r'\b(?:was|were|has been|had been) signed\b',r'\b(?:was|were|has been|had been) not signed\b'),
    ('delivery',r'\b(?:was|were|has been|had been) delivered\b',r'\b(?:was|were|has been|had been) not delivered\b'),
    ('closing',r'\b(?:was|were|has been|had been) closed\b',r'\b(?:was|were|has been|had been) not closed\b'),
    ('approval',r'\b(?:was|were|has been|had been) approved\b',r'\b(?:was|were|has been|had been) not approved\b'),
    ('filing',r'\b(?:was|were|has been|had been) filed\b',r'\b(?:was|were|has been|had been) not filed\b'),
    ('payment',r'\b(?:was|were|has been|had been) paid\b',r'\b(?:was|were|has been|had been) not paid\b'),
    ('withdrawal',r'\b(?:was|were|has been|had been) withdrawn\b',r'\b(?:was|were|has been|had been) not withdrawn\b'),
]
STATUS_RE = [(n,re.compile(p,re.I),re.compile(q,re.I)) for n,p,q in STATUSES]
AMOUNT=re.compile(r'(?P<value>\$\d[\d,]*(?:\.\d+)?(?:\s+(?:million|billion))?)(?![\d.])',re.I)
DATE=re.compile(r'\b(?P<month>January|February|March|April|May|June|July|August|September|October|November|December) (?P<day>[1-9]|[12]\d|3[01]), (?P<year>20[0-3]\d)\b')
EXPLICIT=re.compile(r'\b(?:exclusive|non-exclusive)\b',re.I)
NONFINAL=re.compile(r'\b(?:if|unless|subject to|would|may|could|expected|proposed|scheduled|assuming|provided that)\b',re.I)


def verification_prompt(tok, claim, excerpts):
    evidence='\n'.join(f"[{n}] {r}" for n,r in enumerate(excerpts,1))
    return template(tok,INSTRUCTION,f"Claim: {claim}\nOriginal source excerpts:\n{evidence}")


def reword_training(claim, style):
    """Change surface forms while preserving the source facts and polarity."""
    text=DATE.sub(lambda m:f"{m['day']} {m['month']} {m['year']}",claim)
    text=re.sub(r'\$(\d[\d,]*(?:\.\d+)?)',lambda m:'USD '+m[1].replace(',',''),text)
    choices=[
        ('signed','formally signed'),('executed','formally executed'),
        ('delivered','successfully delivered'),('paid','paid out'),
        ('filed','filed of record'),('approved','given approval'),
        ('closed','brought to a close'),('withdrawn','formally withdrawn'),
    ]
    for word,alternative in choices:
        text=re.sub(r'(\b(?:was|were|been)(?: not)? )'+word+r'\b',
                    lambda m:m[1]+alternative,text,count=1,flags=re.I)
    for source,target in [('with respect to','concerning'),('under the agreement','pursuant to the agreement'),
                          ('entered into','concluded'),('non-exclusive','without exclusivity')]:
        text=re.sub(r'\b'+source+r'\b',target,text,count=1,flags=re.I)
    return ('For this matter, ' if style==1 else 'The record indicates that ' if style==2 else '')+text


def file_sentences(path):
    raw=original(path)
    for line in re.finditer(r'[^\n]{40,2500}',raw):
        for hit in re.finditer(r'[^.!?]+(?:[.!?](?!\d)|$)',line.group()):
            text=hit.group().strip(' \r\t*|')
            if not 68<=len(text)<=490 or len(text.split())<11 or '|' in text:
                continue
            a=line.start()+hit.start()+hit.group().find(text)
            yield text,a


def alternatives(text):
    if NONFINAL.search(text):
        return
    for name,positive,negative in STATUS_RE:
        m=negative.search(text)
        if m:
            replacement=re.sub(r'\s+not\b','',m.group(),flags=re.I)
        else:
            m=positive.search(text)
            if not m:
                continue
            replacement=re.sub(r'\s+(\w+)$',r' not \1',m.group())
        yield name,m.start(),m.end(),replacement
    for name,regex in [('amount',AMOUNT),('date',DATE),('exclusivity',EXPLICIT)]:
        matches=list(regex.finditer(text))
        if len(matches)!=1:
            continue
        m=matches[0]
        if name=='amount':
            val=m.group()
            pos=next(i for i,c in enumerate(val) if c.isdigit() and c!='0') if any(c in '123456789' for c in val) else None
            if pos is None:
                continue
            digit=str(1+(int(val[pos])+1)%9)
            alt=val[:pos]+digit+val[pos+1:]
        elif name=='date':
            alt=f"{m['month']} {int(m['day'])%28+1}, {m['year']}"
        else:
            if not re.match(r'\s+(?:licen[cs]e|right|distribution|territory|arrangement)',text[m.end():],re.I):
                continue
            alt='exclusive' if m.group().lower()=='non-exclusive' else 'non-exclusive'
        yield name,m.start(),m.end(),alt


def partition(matter):
    bucket=stable('near-miss-matter-v1:'+matter)%100
    return 'train' if bucket<72 else 'development' if bucket<85 else 'passage-test'


def group_for_file(card):
    path=card['path']
    lines=list(file_sentences(path))
    viable=[]
    for text,offset in lines:
        for kind,a,b,new_value in alternatives(text):
            changed=text[:a]+new_value+text[b:]
            if changed==text:
                continue
            if kind in ('amount','date') and not re.search(r'\b(?:is|was|were|equals|paid|closed|signed|executed|delivered|totaled|amounted|dated)\b',text,re.I):
                continue
            viable.append((kind,text,offset,a,b,changed,new_value))
    if not viable:
        return
    kind,text,offset,a,b,changed,new_value=min(viable,key=lambda v:stable(path+v[1]+v[0]))
    words=set(re.findall(r'\b\w{4,}\b',text.lower()))
    related=[]
    for other,where in lines:
        if abs(where-offset)<len(text)+100 or text[a:b].lower() in other.lower() or new_value.lower() in other.lower():
            continue
        common=words&set(re.findall(r'\b\w{4,}\b',other.lower()))
        if len(common)<2:
            continue
        if any(x in other.lower() for x in ['draft','not signed','not delivered','not closed']) and kind not in ('amount','date'):
            continue
        related.append((len(common),other,where))
    if not related:
        return
    _,irrelevant,unknown_offset=max(related,key=lambda r:(r[0],-stable(r[1])))
    source=span(path,offset,offset+len(text))
    unknown=span(path,unknown_offset,unknown_offset+len(irrelevant))
    # Change the evidence, keeping the claim exactly the same across outcomes.
    # Reverse which wording is claimed so that negative wording can be supported.
    flip=stable('flip:'+path)%2
    claim=changed if flip else text
    support,contradicted=(changed,text) if flip else (text,changed)
    return dict(matter=card['matter'],path=path,kind=kind,claim=claim,source=source,
                withheld=unknown,counterfactual=changed,decisive_text=text[a:b],
                evidence=[support,contradicted,irrelevant])


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    outputs={k:[] for k in ('train','development','passage-test')}
    cards=rows(STUDY/'verified-cards.jsonl')
    selected=Counter()
    for card in sorted(cards,key=lambda r:stable('file-v1:'+r['path'])):
        if selected[card['matter']]>=24:
            continue
        group=group_for_file(card)
        if group:
            outputs[partition(card['matter'])].append(group)
            selected[card['matter']]+=1
    assert all(len(samples)>=100 for samples in outputs.values())
    for split,samples in outputs.items():
        write_rows(DATA/(split+'.jsonl'),samples)
    summary={k:dict(groups=len(v),matters=len({r['matter'] for r in v}),
                    kinds=dict(Counter(r['kind'] for r in v))) for k,v in outputs.items()}
    save(DATA/'data.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main()
