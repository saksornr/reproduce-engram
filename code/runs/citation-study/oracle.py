"""Dev-only writer test: supply the right file and isolate selection from writing."""
import collections
from config import *
from evidence import Sources
from solve import batch
from runner import Calls
from engram_repro.grade.rules import classify,stem
def main(quoted=False):
    lib=Sources();calls=Calls(engine());index={(m,stem(n)):p for p,(_,m,n) in lib.docs.items()}
    groups=[]
    for i in DEV:
        q=request(i); gold=collections.defaultdict(list)
        for c in load(ROOT/'data/tasks'/i/'task.json')['criteria']:
            r=classify(c)
            if r and r.kind=='doc':
                gold[r.matter].extend(index[r.matter,f] for f in r.files)
        if not gold:continue
        groups.append((i,q,gold))
    for name in ['natural','oracle']:
        tasks=[]
        for i,q,gold in groups:
            ms={}
            for m,keys in gold.items():
                docs=lib.retrieve(m,q['question'],3,only=list(dict.fromkeys(keys)) if name=='oracle' else None)
                ms[m]=dict(new=docs,old=docs)
            tasks.append(dict(task_id=i,question=q['question'],title=q['title'],selected=list(gold),reopen=[],matters=ms))
        accounts=[dict(pt=0,ct=0,remaining=65000,skips=collections.Counter()) for _ in tasks]
        if quoted:
            from extractive_reader import quoted_reviews
            result=batch(calls,tasks,accounts,'oracle',None,reader=quoted_reviews)
        else:result=batch(calls,tasks,accounts,'oracle',None)
        n=('citation-dev-quoted-' if quoted else 'citation-dev-')+name
        write_rows(ROOT/'runs'/n/(n+'.eval.jsonl'),result)
if __name__=='__main__':
    import sys
    main('quoted' in sys.argv[1:])

