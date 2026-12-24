"""Complete source index with exact character and line coordinates in the converted files."""
import bisect
import collections
import functools
import math
import re
import sqlite3
from pathlib import Path
from config import DB, HERE, STUDY, WORK, load, rows, save
from engram_repro.env.evidence import STOP_WORDS

STOP = set(STOP_WORDS) | set("firm matters matter client looking request please want need know give across practice group something involved question research preparing advice pull files file document documents examples our".split())
WORD = re.compile(r"[a-zA-Z0-9]+")
def terms(s):
    return [w for w in WORD.findall(s.lower()) if w not in STOP and len(w)>2]

@functools.lru_cache(maxsize=256)
def original(path):
    return (WORK / path).read_text(errors="replace")

def span(path, start, end):
    raw = original(path)
    if not (0 <= start < end <= len(raw)):
        raise ValueError((path, start, end))
    return dict(path=path, start=start, end=end, line=1+raw.count("\n",0,start),
                end_line=1+raw.count("\n",0,end-1), quote=raw[start:end])

def valid(s, matter):
    p=Path(s['path'])
    return len(p.parts)>2 and p.parts[:2]==('matters',matter) and s==span(s['path'],s['start'],s['end'])

def blocks(raw):
    body=raw.find('\n',raw.find('\n')+1)+1
    words=list(re.finditer(r'\S+',raw[body:]))
    for j in range(0,len(words),80):
        yield body+words[j].start(),body+words[min(j+99,len(words)-1)].end()

def build():
    if DB.exists():
        return
    tmp=DB.with_suffix('.building'); tmp.unlink(missing_ok=True)
    cards=rows(STUDY/'verified-cards.jsonl')
    db=sqlite3.connect(tmp)
    db.execute("PRAGMA journal_mode=OFF");db.execute("PRAGMA synchronous=OFF")
    db.executescript('CREATE TABLE doc(id INTEGER PRIMARY KEY,matter TEXT,path TEXT UNIQUE,name TEXT); CREATE INDEX doc_matter ON doc(matter); CREATE VIRTUAL TABLE globalfiles USING fts5(title,body, tokenize="porter unicode61");')
    count=0; previous=''
    for k,card in enumerate(cards,1):
        m,p=card['matter'],card['path'];raw=original(p);name=raw.split('\n',1)[0].lstrip('# ').strip()
        table='s'+m.replace('-','')
        if m!=previous:
            db.execute(f'CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING fts5(doc UNINDEXED,start UNINDEXED,end UNINDEXED,body,tokenize="porter unicode61")')
            previous=m
        db.execute('INSERT INTO doc VALUES(?,?,?,?)',(k,m,p,name))
        db.execute('INSERT INTO globalfiles(rowid,title,body) VALUES(?,?,?)',(k,p,raw))
        spans=[(k,a,b,raw[a:b]) for a,b in blocks(raw)]
        db.executemany(f'INSERT INTO {table} VALUES(?,?,?,?)',spans);count+=len(spans)
        if k%500==0:
            db.commit();print('indexed',k,count,flush=True)
    if len(cards)!=9288 or db.execute('select count(distinct matter) from doc').fetchone()[0]!=266:
        raise ValueError('Incomplete matter registry')
    db.commit();db.close();tmp.replace(DB)
    save(HERE/'index.json',dict(documents=len(cards),matters=266,spans=count))

class Sources:
    def __init__(self):
        self.db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        self.docs={};self.by_matter=collections.defaultdict(list)
        for i,m,p,n in self.db.execute('select id,matter,path,name from doc'):
            self.docs[p]=(i,m,n);self.by_matter[m].append(p)
        self.cards={r['path']:r for r in rows(STUDY/'verified-cards.jsonl')}
    def card(self,p):
        r=self.cards[p]; raw=original(p); lines=raw.splitlines(keepends=True)
        a=sum(len(line) for line in lines[:r['line']-1]); offset=raw.find(r['quote'],a)
        if offset<0: raise ValueError(p)
        return span(p,offset,offset+len(r['quote']))
    @staticmethod
    def query(q):
        ws=list(dict.fromkeys(terms(q)))[:42]
        return ' OR '.join('"'+w+'"' for w in ws) or '"matter"'
    def global_matters(self,q):
        sql='select rowid from globalfiles where globalfiles match ? order by bm25(globalfiles,6,1) limit 100'
        ids=[r[0] for r in self.db.execute(sql,(self.query(q),))]
        names={i:m for i,m,n in self.docs.values()}
        return list(dict.fromkeys(names[i] for i in ids))
    def retrieve(self,m,q,limit=12,only=None):
        paths=self.by_matter[m] if only is None else list(only)
        if not paths:return []
        table='s'+m.replace('-',''); idx={self.docs[p][0]:p for p in paths}
        query=f'select doc,start,end from {table} where {table} match ? order by rank limit 480'
        hits=collections.defaultdict(list)
        for pos,(i,a,b) in enumerate(self.db.execute(query,(self.query(q),))):
            if i in idx and len(hits[i])<3:hits[i].append((pos,a,b))
        qw=set(terms(q)); ranked=[]
        for p in paths:
            i,_,name=self.docs[p]; title=set(terms(name)); common=qw&title
            title_score=len(common)/math.sqrt(max(1,len(title)))
            matched=hits[i]
            quality=(1.4/(1+matched[0][0]/12) if matched else 0)+title_score
            ranked.append((quality,p,matched))
        best=[]
        for quality,p,matched in sorted(ranked,key=lambda x:(-x[0],x[1]))[:limit]:
            snippets=[span(p,a,b) for _,a,b in matched[:2]] or [self.card(p)]
            best.append(dict(path=p,name=self.docs[p][2],score=quality,spans=snippets))
        return best

if __name__=='__main__':build()

