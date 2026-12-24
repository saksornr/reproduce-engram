"""Add verified primary evidence to a complete archived 4B answer."""
import argparse
import collections
import re
from pathlib import Path

from config import HERE, OLD, FRESH, OLD_RUN, ROOT, engine, file, load, request, save, template, write_rows
from extractive_reader import sentences
from runner import Calls, fields, items
from solve import cite
from sources import Sources, valid, terms
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

MATTER_LINE = re.compile(r'^-\s+(\d{4}-\d{5})\b')
ANSWER_HEADER = '\n## Answer\n'
PROOF_SCHEMA = fields(dict(evidence=items(fields(dict(
    source=dict(type='integer', minimum=1, maximum=20), statement=dict(type='string'))), 2)))
SELECT = (
    'Find the original record that proves a specific requested fact for this matter. '
    'Choose up to two different useful source documents. Choose an operative agreement, '
    'closing record or actual correspondence when it proves execution, terms or delivery. '
    'A similar topic or a proposed action is insufficient. For each chosen numbered passage, '
    'state the precise fact it proves in one short sentence. Preserve dates, qualifications and status.'
)
VERIFY = (
    'Does the supplied original passage directly support this specific statement and does the '
    'statement answer some material part of the research request? Verify entity, quantity, date and status. '
    'Answer Yes or No.'
)


def original_lines(answer):
    listing, _, _ = answer.partition(ANSWER_HEADER)
    return {m.group(1): line for line in listing.splitlines() if (m := MATTER_LINE.match(line))}


def cite_inline(answer, additions):
    listing, separator, body = answer.partition(ANSWER_HEADER)
    def update(line):
        match = MATTER_LINE.match(line)
        if not match or match.group(1) not in additions:
            return line
        fresh = ' '.join(f"{r['statement']} [{cite(r['span'],r['name'])}]" for r in additions[match.group(1)])
        return line + ' ' + fresh
    return '\n'.join(map(update, listing.split('\n'))) + separator + body


def candidates(library, task, matter, draft, line):
    q = task['question']
    pool = collections.defaultdict(float)
    records = {}
    cited = [p for p in library.by_matter[matter] if p in line]
    # Multiple independent searches keep a single broad lexical query from
    # burying file types named by the original question or by the 4B planner.
    queries = [(1.25,task['title']), (1.0,q)]
    queries.extend((.8,v) for v in draft['queries'][:3] if v)
    for boost, query in queries:
        for rank, doc in enumerate(library.retrieve(matter,query,8)):
            pool[doc['path']] += boost/(4+rank)
            records.setdefault(doc['path'],doc)
    next_paths = [p for p in sorted(pool,key=lambda p:(-pool[p],p)) if p not in cited][:7]
    existing = library.retrieve(matter,q,2,only=cited) if cited else []
    source_docs = existing + [records[p] for p in next_paths]
    output = []
    for doc in source_docs:
        chosen = sentences(doc,q+' '+task['title'])
        output.extend(chosen[:2])
    return output


def run(cohort):
    library = Sources()
    calls = Calls(engine())
    calls.params['supplement'] = (SamplingParams(temperature=0,max_tokens=240,
        structured_outputs=StructuredOutputsParams(json=PROOF_SCHEMA)),None)
    ids = OLD if cohort == 'historical' else FRESH
    path = ROOT/'runs'/f'citation-append-{cohort}'
    cache = path/'answers'
    for start in range(0,len(ids),8):
        tasks = []
        proof_jobs = []
        for i in ids[start:start+8]:
            if (cache/(i+'.json')).exists():
                continue
            baseline = load(OLD_RUN/'answers/frozen'/(i+'.json'))
            ls = original_lines(baseline['answer'])
            task = request(i)
            draft = load(file('draft',i))
            account = dict(pt=baseline['prompt_tokens'], ct=baseline['completion_tokens'],
                           remaining=max(5000,int(.28*baseline['trajectory_tokens'])),skips=collections.Counter())
            sources = {}
            tasks.append((i,baseline,account,sources))
            for m in baseline['selected']:
                refs = candidates(library,task,m,draft,ls.get(m,''))
                sources[m] = refs
                if not refs:
                    continue
                context = '\n'.join(f"[{j}] {r['name']} | {r['span']['quote']}"
                                    for j,r in enumerate(refs,1))
                prompt = template(calls.tok,SELECT,f"{task['question']}\nMatter {m}\n{context}")
                proof_jobs.append((i,m,account,refs,prompt,task['question']))
        proposals = []
        results = calls.run([(a,p) for _,_,a,_,p,_ in proof_jobs],'supplement',reserve=600)
        for (i,m,a,refs,_,question),result in zip(proof_jobs,results):
            seen_paths = set()
            for item in (result or {}).get('evidence',[]):
                j = item.get('source',0)
                statement = ' '.join(item.get('statement','').split())
                if not statement or not 1 <= j <= len(refs) or 'matters/' in statement or '##' in statement:
                    continue
                source = refs[j-1]
                if source['span']['path'] in seen_paths or not valid(source['span'],m):
                    continue
                seen_paths.add(source['span']['path'])
                prompt = template(calls.tok,VERIFY,f"{question}\nClaim: {statement}\n"
                                  f"Document: {source['name']}\n{source['span']['quote']}")
                proposals.append((i,m,a,dict(statement=statement,**source),prompt))
        accepted = collections.defaultdict(lambda:collections.defaultdict(list))
        results = calls.run([(a,p) for _,_,a,_,p in proposals],'binary')
        for (i,m,_,claim,_),scores in zip(proposals,results):
            if scores and scores[1] > scores[0]:
                accepted[i][m].append(claim)
        for i,baseline,a,sources in tasks:
            answer = cite_inline(baseline['answer'],accepted[i])
            if not accepted[i]:
                assert answer == baseline['answer']
            save(cache/(i+'.json'),dict(task_id=i,model='citation-append',answer=answer,
                selected=baseline['selected'], additions=accepted[i],
                staged={m:list(dict.fromkeys(r['span']['path'] for r in refs)) for m,refs in sources.items()},
                prompt_tokens=a['pt'],completion_tokens=a['ct'],trajectory_tokens=a['pt']+a['ct'],
                budget_skips=dict(a['skips'])))
        print('baseline evidence repair',cohort,min(start+8,len(ids)),flush=True)
    write_rows(path/(path.name+'.eval.jsonl'),[load(cache/(i+'.json')) for i in ids])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cohort',choices=('historical','fresh'))
    run(parser.parse_args().cohort)
