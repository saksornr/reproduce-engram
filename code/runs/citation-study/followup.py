"""A development-only gate for quoting exact responsive sentences."""
import statistics
import time
from config import *
from engram_repro.grade.rules import classify
def doc_score(name):
    n='citation-dev-'+name;p=ROOT/'runs'/n/'judged'/(n+'.eval.judged.jsonl')
    while not p.exists():time.sleep(4)
    pairs=[]
    for r in rows(p):
        for c in load(ROOT/'data/tasks'/r['task_id']/'task.json')['criteria']:
            rule=classify(c)
            if rule and rule.kind=='doc':pairs.append(r['judge'][c['id']])
    assert len(pairs)==21
    return sum(pairs)
def main():
    scores={n:doc_score(n) for n in ('natural','oracle','quoted-natural','quoted-oracle')}
    passed=scores['quoted-oracle']>=scores['oracle']+2 and scores['quoted-natural']>=scores['natural']
    save(HERE/'quote-gate.json',dict(dev=scores,evaluate=passed,gate='at least two more oracle document passes and no natural-retrieval regression'))
    if not passed:return
    from runner import Calls
    from solve import account,batch
    from extractive_reader import quoted_reviews
    calls=Calls(engine());budget=load(HERE/'budget.json')
    adapter=MODELS/f"step-{load(HERE/'selection.json')['step']:02d}"
    for co,ids in [('historical',OLD),('fresh',FRESH)]:
        mean=statistics.mean(budget[i]['residual'] for i in ids)
        for off in range(0,len(ids),10):
            sub=[i for i in ids[off:off+10] if not (HERE/'answers/quoted'/(i+'.json')).exists()]
            if not sub:continue
            ts=[load(HERE/'packets'/(i+'.json')) for i in sub]
            rs=batch(calls,ts,[account(budget[i],mean,'rescue') for i in sub],'rescue',adapter,reader=quoted_reviews)
            for r in rs:
                r['model']='citation-quoted';save(HERE/'answers/quoted'/(r['task_id']+'.json'),r)
            print('exact sentence',co,off+len(sub),flush=True)
        n='citation-quoted-'+co
        write_rows(ROOT/'runs'/n/(n+'.eval.jsonl'),[load(HERE/'answers/quoted'/(i+'.json')) for i in ids])
if __name__=='__main__':main()

