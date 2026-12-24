"""Two independent searches over source passages, document cards and matter summaries."""
import collections
import json
import sqlite3
import sys
import time
from common import HERE,ROOT,STUDY,TRAIN,DEV,TEST,file,load,request,save,training_ids
sys.path.insert(0,str(STUDY))
from evidence import query, decode_mid

class Search:
    def __init__(self):
        self.notes={r['matter']:r['note'] for r in map(json.loads,(STUDY/'notes.jsonl').open())}
        self.cards={r['path']:r for r in map(json.loads,(STUDY/'verified-cards.jsonl').open())}
        self.db=sqlite3.connect((STUDY/'passages.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)
        self.memory=sqlite3.connect(':memory:')
        self.memory.execute("CREATE VIRTUAL TABLE cards USING fts5(mid UNINDEXED,path,quote,tokenize='porter unicode61')")
        self.memory.executemany('INSERT INTO cards VALUES(?,?,?)',[(r['matter'],p,r['quote']) for p,r in self.cards.items()])
        self.memory.execute("CREATE VIRTUAL TABLE notes USING fts5(mid UNINDEXED,body,tokenize='porter unicode61')")
        self.memory.executemany('INSERT INTO notes VALUES(?,?)',self.notes.items())

    def find(self,queries):
        matter_scores=collections.Counter();doc_scores=collections.defaultdict(collections.Counter)
        evidence={}
        for text in dict.fromkeys(queries):
            q=query(text)
            sources=[
                (self.db,'SELECT mid,path,text FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,0,2,1) LIMIT 550',1.2),
                (self.memory,'SELECT mid,path,quote FROM cards WHERE cards MATCH ? ORDER BY bm25(cards,0,2.4,1) LIMIT 330',1.0)]
            for db,sql,weight in sources:
                seen=set();docs=set()
                for m,p,s in db.execute(sql,(q,)):
                    if db is self.db:m=decode_mid(m)
                    if m not in seen:
                        matter_scores[m]+=weight/(9+len(seen));seen.add(m)
                    if p not in docs:
                        doc_scores[m][p]+=weight/(12+len(docs)**.77);docs.add(p)
                    if db is self.db:
                        evidence.setdefault(p,[])
                        if len(evidence[p])<3 and s not in evidence[p]:evidence[p].append(s)
            for j,(m,) in enumerate(self.memory.execute('SELECT mid FROM notes WHERE notes MATCH ? ORDER BY rank LIMIT 55',(q,))):
                matter_scores[m]+=.8/(9+j)
        return matter_scores,doc_scores,evidence

    def build(self,tid,second=False):
        task=request(tid);queries=[task['title'],task['question']]
        first=load(file('initial',tid)) if second else None
        if second:
            practice=load(file('draft',tid))
            queries+=practice['queries']
        scores,docs,evidence=self.find(queries)
        if second:
            old=[r['id'] for r in first['rows']]
            # Reserve places for new matters, even when the first search was confident.
            new=[m for m,s in scores.most_common() if m not in old][:24]
            selected=old+new
        else:selected=[m for m,s in scores.most_common(16)]
        rows=[]
        for m in selected:
            paths=[p for p,s in docs[m].most_common(5)]
            if first:
                prev=next((r for r in first['rows'] if r['id']==m),None)
                if prev:paths=list(dict.fromkeys(paths+[x['path'] for x in prev['docs']]))[:6]
            records=[]
            for p in paths:
                card=self.cards[p]
                records.append(dict(path=p,quote=card['quote'],line=card['line'],passages=evidence.get(p,[])[:2]))
            rows.append(dict(id=m,note=self.notes[m],rank=sorted(scores,key=scores.get,reverse=True).index(m)+1,docs=records))
        return dict(**task,queries=queries,rows=rows)

if __name__=='__main__':
    stage=sys.argv[1];split=sys.argv[2]
    subset={'train':training_ids,'dev':lambda:DEV,'test':lambda:TEST}[split]()
    search=Search()
    for tid in subset:
        f=file(stage,tid)
        if stage=='expanded':
            for _ in range(900):
                if file('draft',tid).exists():break
                time.sleep(3)
        if not f.exists():save(f,search.build(tid,stage=='expanded'))
    print(stage,split,len(subset),flush=True)
