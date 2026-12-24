"""Measure revisiting additional matters after the original evidence review."""
import statistics
from config import *
from runner import Calls
from solve import account, batch


def main():
    calls = Calls(engine())
    budgets = load(HERE / 'budget.json')
    step = load(HERE / 'selection.json')['step']
    adapter = MODELS / f'step-{step:02d}'
    for cohort, ids in [('historical', OLD), ('fresh', FRESH)]:
        baseline_budget = statistics.mean(budgets[i]['residual'] for i in ids)
        directory = HERE / 'answers' / 'protected'
        for start in range(0, len(ids), 10):
            group = [i for i in ids[start:start+10] if not (directory / (i+'.json')).exists()]
            if not group:
                continue
            packets = [load(HERE / 'packets' / (i+'.json')) for i in group]
            accounts = [account(budgets[i], baseline_budget, 'rescue') for i in group]
            for result in batch(calls, packets, accounts, 'rescue', adapter, protect_existing=True):
                result['model'] = 'citation-protected'
                save(directory / (result['task_id']+'.json'), result)
            print('protect existing evidence', cohort, start+len(group), flush=True)
        name = f'citation-protected-{cohort}'
        write_rows(ROOT / 'runs' / name / (name+'.eval.jsonl'), [load(directory / (i+'.json')) for i in ids])


if __name__ == '__main__':
    main()
