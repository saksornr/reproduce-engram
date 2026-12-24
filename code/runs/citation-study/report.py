"""Reconcile assigned tasks, provenance, token ledgers and independent judgments."""
import collections
import random
import statistics as st
import time
from config import *
from sources import Sources,valid,original
from engram_repro.grade.rules import classify,load_tasks,stem,asserted_ids
from engram_repro.tasks.split import components
tasks=load_tasks(ROOT/'data/tasks')
families=components(tasks)
def graded(n):
    p=ROOT/'runs'/n/'judged'/(n+'.eval.judged.jsonl')
    while not p.exists():time.sleep(4)
    result=rows(p)
    for r in result:
        keys={c['id'] for c in tasks[r['task_id']]['criteria']}
        assert keys==set(r['judge'])==set(r['judge_reasoning'])
        assert all(type(v)==bool for v in r['judge'].values())
        assert not any(v.startswith('unparseable judge output') for v in r['judge_reasoning'].values())
    return result

def acc(r):return st.mean(r['judge'].values())
def scores(rs):
    hit=count=0
    for r in rs:
        for c in tasks[r['task_id']]['criteria']:
            rule=classify(c)
            if rule and rule.kind=='doc':
                count+=1;hit+=r['judge'][c['id']]
    return dict(n=len(rs),mean=st.mean(map(acc,rs)),full=sum(all(r['judge'].values()) for r in rs),
                doc=hit,doc_total=count,tokens=st.mean(r['trajectory_tokens'] for r in rs))
def paired(left,right):
    a={r['task_id']:r for r in left};b={r['task_id']:r for r in right}
    assert a.keys()==b.keys()
    weights=[]
    for f in families:
        ids=[i for i in f if i in a]
        if not ids:continue
        docs=[(i,c['id']) for i in ids for c in tasks[i]['criteria'] if (rule:=classify(c)) and rule.kind=='doc']
        weights.append((len(ids),sum(acc(a[i])-acc(b[i]) for i in ids),
                  sum(int(all(a[i]['judge'].values()))-int(all(b[i]['judge'].values())) for i in ids),
                  len(docs),sum(int(a[i]['judge'][k])-int(b[i]['judge'][k]) for i,k in docs)))
    def calc(v):
        n,m,f,k,d=map(sum,zip(*v));return [100*m/n,100*f/n,100*d/k if k else None]
    sims=[[],[],[]];rng=random.Random(79)
    for _ in range(4000):
        for s,val in zip(sims,calc(rng.choices(weights,k=len(weights)))):
            if val is not None:s.append(val)
    def interval(v):
        v=sorted(v);return [v[int(.025*len(v))],v[min(len(v)-1,int(.975*len(v)))]]
    return dict(metrics=['mean_pp','all_pass_pp','doc_pp'],delta=calc(weights),ci95=[interval(v) for v in sims],families=len(weights))
def counts(rs,base,lib):
    d=collections.Counter(); skips=collections.Counter(); prev={r['task_id']:r for r in base}
    for r in rs:
        i=r['task_id'];before=set(prev[i]['selected']);after=set(r['selected']); trace=r['trace']
        registry=set(lib.by_matter); assert asserted_ids(r['answer'])&registry>=after
        assert r['answer'].startswith('## Qualifying matters\n') and '\n## Answer\n' in r['answer']
        assert r['trajectory_tokens']==r['prompt_tokens']+r['completion_tokens']>0
        d['new_matters']+=len(after-before)
        d['extra_reads']+=sum(t['extra_read'] for t in trace.values())
        skips.update(r['budget_skips'])
        rules=[(c,classify(c)) for c in tasks[i]['criteria']]
        gold=next((set(x.allow) for _,x in rules if x and x.kind=='precision'),None)
        if gold is not None:
            d['recover_correct']+=len((after-before)&gold);d['recover_spurious']+=len((after-before)-gold)
        for m,t in trace.items():
            for f in t['findings']:
                s=f['span'];assert valid(s,m) and lib.docs[s['path']][2]==f['name']
                assert f['name'] in r['answer'] and s['path'] in r['answer'];d['verified_source_claims']+=1
            d['selected_without_finding']+=int(t['qualified'] and not t['findings'])
        for c,rule in rules:
            if not rule or rule.kind!='doc':continue
            m=rule.matter;t=trace.get(m,{});keys=set(rule.files)
            def matched(paths):return bool(keys & {stem(lib.docs[p][2]) for p in paths})
            d['doc_total']+=1;d['correct_matter_selected']+=m in after
            if m not in after:continue
            d['top3']+=matched(t.get('ranked',[])[:3])
            d['in_read']+=matched(t.get('read',[]))
            d['cited_file']+=matched([f['span']['path'] for f in t.get('findings',[])])
    return dict(d),dict(skips)
def main():
    gate_path=HERE/'quote-gate.json'
    while not gate_path.exists():time.sleep(4)
    quote_gate=load(gate_path)
    arms=ARMS+['protected']+(['quoted'] if quote_gate['evaluate'] else [])
    lib=Sources();each={};deltas={};details={}
    for co,ids in [('historical',OLD),('fresh',FRESH)]:
        base=graded('list-trained-'+co);control=graded('list-frozen-'+co)
        groups=dict(baseline=base,previous_frozen=control)
        details[co]={}
        for a in arms:
            n=f'citation-{a}-{co}';rs=graded(n);groups[a]=rs
            assert len(rs)==len(ids) and {r['task_id'] for r in rs}==set(ids)
            diag,skips=counts(rs,base,lib)
            ap=HERE/'audits'/(n+'.json')
            while not ap.exists():time.sleep(4)
            au=load(ap);s=au['ratings']
            details[co][a]=dict(retrieval=diag,budget_skips=skips,claim_audit=dict(total=au['total'],sample=len(s),supported=sum(r['supported'] for r in s),all_relevant=sum(r['all_relevant'] for r in s)))
        each[co]={k:scores(rs) for k,rs in groups.items()}
        for a in arms:
            assert each[co][a]['tokens'] <= each[co]['baseline']['tokens']*(1.25 if a=='wider' else 1)+1
        deltas[co]={a+'-vs-'+b:paired(groups[a],groups[b]) for a,b in [('writer','baseline'),('frozen','writer'),('trained','frozen'),('rescue','trained'),('rescue','baseline'),('rescue','previous_frozen'),('wider','rescue')]}
        deltas[co]['protected-vs-trained']=paired(groups['protected'],groups['trained'])
        if 'quoted' in groups:
            deltas[co]['quoted-vs-rescue']=paired(groups['quoted'],groups['rescue'])
    dev={m:scores(graded('citation-dev-'+m)) for m in ['natural','oracle','quoted-natural','quoted-oracle']}
    selection=load(HERE/'selection.json');c=selection['step']
    commit_log=HERE/'checkpoint-commits.jsonl'
    commits=rows(commit_log) if commit_log.exists() else []
    checkpoint=next((r for r in commits if r['step']==c), {'step':c})
    train=load(MODELS/'finished.json'); extras=load(HERE/'extra-study-cost.json'); practice=load(HERE/'practice.json')
    prior=load(OLD_RUN/'metrics.json')['archived']['35B']
    h=each['historical']['rescue'];f=each['fresh']['rescue']
    gates=dict(document=h['doc']>=50,mean=h['mean']>=each['historical']['previous_frozen']['mean'],
               all_pass=h['full']>=each['historical']['previous_frozen']['full'],sixty=h['mean']>=.6)
    results=dict(cohorts=each,diagnostics=details,paired=deltas,dev=dev,selection=selection,training=train,
                 index=load(HERE/'index.json'),first_exercise_pass=load(HERE/'study-cost.json'),second_exercise_pass=extras,
                 practice=practice,checkpoint=checkpoint,gates=gates,quote_gate=quote_gate,arms=arms)
    save(HERE/'metrics.json',results)
    names=dict(baseline='Previous step-36 system',previous_frozen='Previous frozen second search',writer='Evidence-first writer, original files',
               frozen='New retrieval, frozen source ranker',trained='New retrieval, trained source ranker',rescue='Trained ranker with matter reconsideration',wider='One extra read on uncertain requests',quoted='Complete source sentences with matter reconsideration',
               protected='Review original matters before reconsideration')
    lines=['# Finding and citing evidence with the studied 4B','',
           f"The cost-matched system with matter reconsideration passed {h['doc']}/{h['doc_total']} named-document criteria and reached {h['mean']:.2%} mean criteria pass with {h['full']}/80 all-pass. On the additional 45 questions it passed {f['doc']}/{f['doc_total']} named-document criteria and reached {f['mean']:.2%} with {f['full']}/45 all-pass.",'',
           '| Cohort | Condition | Document criteria | Mean criteria pass | All-pass | Tokens/query |','|---|---|---:|---:|---:|---:|']
    for co,g in each.items():
        for a,r in g.items():lines.append(f"| {co} | {names[a]} | {r['doc']}/{r['doc_total']} | {r['mean']:.2%} | {r['full']}/{r['n']} | {r['tokens']:,.0f} |")
    lines+=['',f"The archived 35B scored 77/123 on named-document criteria, {prior['mean']:.2%} mean and {prior['all_pass']}/80 all-pass using its own search interface. The prespecified historical milestones were 50/123, at least the archived frozen control’s mean and 5/80 full passes. The combined milestone was {'met' if all(gates[k] for k in ('document','mean','all_pass')) else 'missed'}.",'','## Where the evidence went','',
           '| Cohort and condition | Keyed matter selected | Accepted file in top three | Accepted file staged for reading | Accepted file cited | Independent claim support | All citations relevant |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for co,g in details.items():
        for a,v in g.items():
            x=v['retrieval'];au=v['claim_audit'];n=x['doc_total']
            lines.append(f"| {co}, {a} | {x.get('correct_matter_selected',0)}/{n} | {x.get('top3',0)}/{n} | {x.get('in_read',0)}/{n} | {x.get('cited_file',0)}/{n} | {au['supported']}/{au['sample']} | {au['all_relevant']}/{au['sample']} |")
    lines+=['','Each retrieval column uses all named-document criteria, counting a missed matter as a miss. The staged count includes prepared reading prompts that the token scheduler could skip. File diagnostics accept the original rubric alternatives. The official judge can also credit a sufficiently clear description. The citation audit samples up to 50 distinct claim-and-source combinations per condition and cohort by a fixed hash, grading excerpts with the local 35B. A system can obtain high citation support by making few claims, so read it alongside official completeness and all-pass.','']
    for co in ('historical','fresh'):
        x=details[co]['rescue']['retrieval'];w=details[co]['wider']['retrieval']
        lines.append(f"- {co.capitalize()}. The cost-matched policy added {x['new_matters']} matters. For questions with explicit qualifying lists, {x.get('recover_correct',0)} additions were qualifying and {x.get('recover_spurious',0)} were extra. The wider policy attempted an extra read on {w['extra_reads']} questions.")
    lines+=['','## Does training help?','']
    for co,g in deltas.items():
        for k in ['trained-vs-frozen','rescue-vs-trained','rescue-vs-baseline','wider-vs-rescue','protected-vs-trained']+(['quoted-vs-rescue'] if 'quoted' in arms else []):
            x=g[k];lo,hi=x['ci95'][0];lines.append(f"- {co.capitalize()}, {k}. Mean changed by {x['delta'][0]:+.2f} percentage points (paired task-family 95% interval {lo:+.2f} to {hi:+.2f}).")
    lines+=['','Both cohorts have been used by earlier experiments and share one firm archive. No evaluation criteria entered document search, candidate generation, training, or checkpoint selection. Paired intervals resample complete task families 4,000 times and do not include judge or training-seed variation.','',
    'The token logs showed that early reconsideration often consumed the allowance for evidence review. The follow-up reordered the review to process existing matters first, then reconsider candidates using the remaining allowance while reserving tokens for synthesis. This follow-up was added after inspecting run diagnostics.','',
    '## Study and development','',
    f"Indexed {results['index']['documents']:,} original files in {results['index']['matters']} matters using {results['index']['spans']:,} windows covering the complete converted bodies. The first self-study pass accepted {results['first_exercise_pass']['accepted']} exercises. The second verified {extras['accepted']} further source-linked exercises. Named training keys supplied 350 criteria from 43 tasks. The support screen produced {train['usable']['benchmark']} usable benchmark slates and {train['usable']['self-study']} usable self-written slates. Unlisted or unclear files were excluded from the loss unless verified as distractors. The student used an eight-update pairwise warm-up and 16 updates with four sampled selections per prompt. The original 35B supplied only evaluation judgments.",'',
    f"Three held-out training-family folds selected step {c}. On the five development tasks with named document criteria, the writer passed {dev['natural']['doc']}/{dev['natural']['doc_total']} with natural retrieval and {dev['oracle']['doc']}/{dev['oracle']['doc_total']} when supplied the named files. Both diagnostics supply the known matter. Supplying the file does not identify the correct passage or tell the writer which claim to make.",'',
    f"The complete-sentence reader passed {dev['quoted-natural']['doc']}/21 with natural retrieval and {dev['quoted-oracle']['doc']}/21 when supplied the named files. It {'met' if quote_gate['evaluate'] else 'missed'} the development threshold of at least two additional known-file passes and at least as many natural-retrieval passes.",'',
    'All model prompt and completion tokens were charged, including the cached initial search and step-36 matter decisions. The matched conditions pooled one fifth of the previous writing budget across each cohort. The wider condition allowed at most 25% more tokens and one targeted read per question. Budgeted skips, cross-validation curves, and full paired differences are recorded in metrics.json. Offline indexing, self-study, training, and judging are excluded from per-query costs.','',
    (f"[Private selected source adapter](https://huggingface.co/saksornr/engram-repro-4b-adapters/tree/main/step-{c:02d})"
     if 'commit' in checkpoint else f"Selected adapter saved locally under `checkpoints/citation-study/step-{c:02d}`.")]
    (HERE/'summary.txt').write_text(lines[2]+'\n\n[Full citation study and comparisons](continuation/citation-study/report.md)\n')
    tmp=HERE/'report.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(HERE/'report.md')
if __name__=='__main__':main()

