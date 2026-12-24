"""Lock the learned checkpoint using only held-out training families."""
import collections
import statistics
import time
from config import *
def main():
    while not all((HERE/f'cv-{f}/finished.json').exists() for f in range(3)) or not (MODELS/'finished.json').exists():time.sleep(5)
    curve=[]
    for step in (0,8,16,24):
        ranks=[r for f in range(3) for r in rows(HERE/f'cv-{f}'/f'validation-{step}.jsonl')]
        assert len({(r['task'],r['criterion']) for r in ranks})==len(ranks)==350
        groups=collections.defaultdict(list)
        for r in ranks:groups[r['task']].append(r['rank'] or 10000)
        hit=statistics.mean(statistics.mean(x<=3 for x in v) for v in groups.values())
        mrr=statistics.mean(statistics.mean(1/x if x<10000 else 0 for x in v) for v in groups.values())
        curve.append(dict(step=step,macro_recall3=hit,macro_mrr=mrr,hit3=sum(bool(r['rank'] and r['rank']<=3) for r in ranks),criteria=len(ranks),tasks=len(groups)))
    # 16 and 24 both include the sampled-reward phase.
    winner=max(curve[2:],key=lambda c:(c['macro_recall3'],c['macro_mrr'],-c['step']))
    save(HERE/'selection.json',dict(step=winner['step'],cross_validation=curve,selection_data='training task families only',historical_target=50))
    print('selected',winner,flush=True)
if __name__=='__main__':main()

