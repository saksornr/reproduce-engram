"""Retrieve the student's extractive cards alongside original passages."""
from collections import Counter
import json,sqlite3
from pathlib import Path
from evidence import OUT,ROOT,Library,query
from prepare import ids

def main():
    cards={r['path']:r for r in map(json.loads,(OUT/'verified-cards.jsonl').open())}
    assert len(cards)==9288
    db=sqlite3.connect(':memory:');db.execute("CREATE VIRTUAL TABLE cards USING fts5(mid,path,quote,tokenize='porter unicode61')")
    db.executemany('INSERT INTO cards VALUES(?,?,?)',[(r['matter'],p,r['quote']) for p,r in cards.items()])
    lib=Library()
    for split in ['dev','eval']:
        dest=OUT/'packets'/('cards-'+split);dest.mkdir(exist_ok=True)
        for tid in ids(split):
            f=dest/(tid+'.json')
            if f.exists():continue
            base=json.loads((OUT/'packets'/('wide-'+split)/(tid+'.json')).read_text())
            title=json.loads((ROOT/'data/tasks'/tid/'task.json').read_text())['title']
            q=query(title,base['question']);rows=db.execute('SELECT mid,path FROM cards WHERE cards MATCH ? ORDER BY bm25(cards,0,2.5,1) LIMIT 1300',(q,)).fetchall()
            old={c['matter']:c for c in base['candidates']};ranks=Counter()
            for i,m in enumerate(old):ranks[m]+=1/(10+i)
            notes={}
            for m,p in rows:notes.setdefault(m,[]).append(p)
            for i,m in enumerate(notes):ranks[m]+=.9/(10+i)
            grp=[]
            for m,_ in ranks.most_common(48):
                original=old.get(m)
                olddocs=original['docs'] if original else lib.packet(title,base['question'],m,False)[1]
                paths=notes.get(m,[])[:5]
                merged=Counter()
                for i,p in enumerate(olddocs):merged[p]+=1/(3+i)
                for i,p in enumerate(paths):merged[p]+=.9/(3+i)
                selected=[p for p,_ in merged.most_common(7)]
                docs={}
                for p in selected:
                    c=cards[p];quote=f"Study card at line {c['line']}: {c['quote']}"
                    docs[p]=(quote+' | '+olddocs[p]) if p in olddocs else quote
                summary='\n'.join(f"{Path(p).name}, line {cards[p]['line']}: {cards[p]['quote'][:270]}" for p in selected[:4])
                grp.append(dict(matter=m,note=summary,docs=docs))
            base['candidates']=grp; tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(base));tmp.replace(f)
        print('complete',split,flush=True)
if __name__=='__main__':main()
