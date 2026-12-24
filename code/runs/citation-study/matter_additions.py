"""Ablate removals and rewriting while using the same verified additions."""
import argparse
import time

from config import FRESH, OLD, ROOT, load, rows, write_rows
from matter_conditions import ANSWER_HEADER, cite


def add_evidence_only(baseline, review):
    if not review['plan'] or review['plan']['mode'] not in {'list','exists'} or not baseline['selected']:
        return baseline['answer'],baseline['selected'],[]
    added=[]
    lines=[]
    for m,c in review['trace'].items():
        if not c['approved'] or c['check']['action']!='add':
            continue
        proof=' '.join('['+cite(s['span'],s['name'])+']' for s in c['check']['refs'])
        lines.append(f"- {m} — {c['decision']['finding']} {proof}")
        added.append(m)
    if not added:
        return baseline['answer'],baseline['selected'],[]
    old, sep, body=baseline['answer'].partition(ANSWER_HEADER)
    if not sep:
        return baseline['answer'],baseline['selected'],[]
    answer=old.rstrip()+'\n'+'\n'.join(lines)+'\n'+sep+body
    return answer,baseline['selected']+added,added


def main(cohort):
    name=f'citation-conditions-{cohort}'
    full=ROOT/'runs'/name/(name+'.eval.jsonl')
    while not full.exists():
        time.sleep(3)
    original=ROOT/'runs'/f'citation-append-{cohort}'/'answers'
    results=[]
    for row in rows(full):
        i=row['task_id']
        base=load(original/(i+'.json'))
        answer,selected,added=add_evidence_only(base,row)
        results.append(dict(task_id=i,model='citation-condition-additions',answer=answer,
            selected=selected,added=added,removed=[],plan=row['plan'],trace=row['trace'],
            prompt_tokens=row['prompt_tokens'],completion_tokens=row['completion_tokens'],trajectory_tokens=row['trajectory_tokens']))
    assert len(results)==len(OLD if cohort=='historical' else FRESH)
    name=f'citation-condition-additions-{cohort}'
    write_rows(ROOT/'runs'/name/(name+'.eval.jsonl'),results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=('historical','fresh'))
    main(parser.parse_args().cohort)
