"""Audit final answers, judge verdicts, retrieval coverage and paired comparisons."""
import json
import random
import re
import statistics as st
from collections import Counter
from pathlib import Path
from evidence import ROOT,OUT
from prepare import ids
from engram_repro.env.prompts import FINAL_FORMAT
from engram_repro.grade.rules import classify,load_tasks,asserted_ids
from engram_repro.tasks.split import components
from engram_repro.study.probes import score

def jl(p):return list(map(json.loads,p.open()))

tasks=load_tasks(ROOT/'data/tasks');expected=set(ids('eval'))
assert expected.isdisjoint(ids('train')) and expected.isdisjoint(ids('dev'))
def read(name):
    path=ROOT/'runs'/name/'judged'/(name+'.eval.judged.jsonl')
    rs=jl(path);assert len(rs)==80 and {r['task_id'] for r in rs}==expected
    for r in rs:
        assert r['judge'].keys()=={c['id'] for c in tasks[r['task_id']]['criteria']}
        assert all(type(x)==bool for x in r['judge'].values())
    return {r['task_id']:r for r in rs}

def metrics(rows):
    stage=Counter();acc=[];full=fmt=bad=matched=ngold=has_all=sets=0;points=[];pt=[];ot=[];tt=[]
    for tid,r in rows.items():
        v=list(r['judge'].values());acc.append(st.mean(v));full+=all(v)
        toks=r['trajectory_tokens'];tt.append(toks);points.append(1e7*st.mean(v)/toks)
        fmt+=bool(FINAL_FORMAT.search(r['answer']));bad+=sum(w.startswith('unparseable judge output') for w in r['judge_reasoning'].values())
        pt.append(r.get('prompt_tokens',0));ot.append(r.get('completion_tokens',0))
        if 'candidates' in r:
            rules=list(filter(None,map(classify,tasks[tid]['criteria'])))
            gold=next((k.allow for k in rules if k.kind=='precision'),None)
            if gold:
                selected={c['matter'] for c in r['candidates'] if 'review' in c};matched+=len(selected&gold);ngold+=len(gold);has_all+=gold<=selected;sets+=1
                pred=asserted_ids(r['answer']);stage['listed_true']+=len(gold&pred);stage['listed_extra']+=len(pred-gold)
                stage['omitted_outside_read']+=len(gold-pred-selected);stage['omitted_after_read']+=len((gold&selected)-pred)
                if r['model']=='proactive-verified':
                    cutoff=gate['threshold'];kept={c['matter'] for c in r['candidates'] if c.get('verification',-100)>cutoff}
                    stage['omitted_by_verifier']+=len((gold&selected)-pred-kept)
                    stage['omitted_after_verifier']+=len((gold&kept)-pred)
    return dict(stage=dict(stage),mean=st.mean(acc),all=full,n=len(acc),points=st.mean(points),tokens=st.mean(tt),input=st.mean(pt),output=st.mean(ot),
        formats=fmt,judge_unparseable=bad,covered=matched,gold=ngold,all_retrieved=has_all,explicit_sets=sets)

families=[x for group in components(tasks) if (x:=[tid for tid in group if tid in expected])]
def paired(a,b):
    ds={i:(st.mean(a[i]['judge'].values())-st.mean(b[i]['judge'].values()),int(all(a[i]['judge'].values()))-int(all(b[i]['judge'].values()))) for i in expected}
    clusters=[(len(f),sum(ds[i][0] for i in f),sum(ds[i][1] for i in f)) for f in families]
    rng=random.Random(23);samps=[[],[]]
    for _ in range(10000):
        n,x,y=map(sum,zip(*rng.choices(clusters,k=len(clusters))))
        samps[0].append(100*x/n);samps[1].append(100*y/n)
    return dict(mean_pp=100*st.mean(v[0] for v in ds.values()),all_pp=100*st.mean(v[1] for v in ds.values()),
                gained=sum(v[1]>0 for v in ds.values()),lost=sum(v[1]<0 for v in ds.values()),
                intervals=[[round(sorted(a)[249],2),round(sorted(a)[9749],2)] for a in samps])
names={'raw':'Frozen Study-Med, raw passages','control':'Frozen Study-Med, own notes','trained':'GRPO reader, same notes','wide':'GRPO midpoint, wider reading','cards':'Same midpoint, source-linked document cards'}
gate=json.loads((OUT/'verification-gate.json').read_text())
if gate['pass_gate']:names['verified']='Source cards plus trained evidence verifier'
rs={k:read('proactive-'+k) for k in names};allm={k:metrics(r) for k,r in rs.items()}
native=read('qwen35-indexed-control');allm['native']=metrics(native)
refpath=ROOT/'artifacts/ch-runs/final/judged/qwen4-35b-a3b.eval.judged.jsonl'
reference={r['task_id']:r for r in jl(refpath)}
assert reference.keys()==expected and all(r['judge'].keys()=={c['id'] for c in tasks[i]['criteria']} for i,r in reference.items())
allm['35b']=metrics(reference)
pairs={'cards_vs_35b':paired(rs['cards'],reference),'cards_vs_wide':paired(rs['cards'],rs['wide']),'trained_vs_35b':paired(rs['trained'],reference),'wide_vs_35b':paired(rs['wide'],reference),'training':paired(rs['trained'],rs['control']),'notes':paired(rs['control'],rs['raw']),'wide_vs_native':paired(rs['wide'],native)}
if gate['pass_gate']:
    pairs['verifier_vs_cards']=paired(rs['verified'],rs['cards'])
    pairs['verified_vs_35b']=paired(rs['verified'],reference)
    pairs['verified_vs_native']=paired(rs['verified'],native)
notes=jl(OUT/'notes.jsonl');practice=jl(OUT/'practice-rollouts.jsonl');training=jl(OUT/'training.jsonl')
probe_rows=jl(OUT/'closed-book.jsonl'); frozen=jl(ROOT/'artifacts/ch-runs/agents/probes.jsonl')+jl(ROOT/'artifacts/ch-runs/agents/fig7.jsonl')
assert [{k:v for k,v in r.items() if k!='response'} for r in probe_rows]==frozen
supplied=Counter(r['origin'] for r in training); experienced=Counter(r['origin'] for r in practice)
summary={'conditions':allm,'paired':pairs,'verification_development':gate,'verification_training':json.loads((OUT/'verifier-training.json').read_text()),'families':len(families),'study_input':sum(r['input_tokens'] for r in notes),'study_output':sum(r['output_tokens'] for r in notes),
 'source_card_study':json.loads((OUT/'cards-ready.json').read_text()),'pages':len(notes),'files':sum(len(r['paths']) for r in notes),'authored_numeric_citations':sum(bool(re.search(r'\[\d+\]',r['note'])) for r in notes),
 'rollouts_with_verbatim_cited_quote':sum(x['grounded'] for x in practice),'rollouts_with_valid_decision':sum(x['decision'] is not None for x in practice),'variable_reward_groups':sum(len({x['reward'] for x in practice[i:i+4]})>1 for i in range(0,len(practice),4)),
 'own_quizzes_available':len(jl(OUT/'self-quizzes.jsonl')),'training_examples':dict(supplied),'sampled_rollouts':dict(experienced),'rollouts':len(practice),
 'closed_book':score(probe_rows),'closed_book_80':score([r for r in probe_rows if r.get('task_id') in expected]),'wide_dev_recall':json.loads((OUT/'dev-shortlist.json').read_text())}
(OUT/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Teacher-free proactive study on Harvey C&H','',
'Qwen3.5-4B Study-Med read document openings and wrote its own matter index before receiving any benchmark request. A rank-16 adapter then learned from four sampled evidence reviews per training prompt. Only original documents and deterministic training-split checks supplied feedback. The archived Qwen4-35B-A3B-FP8 served as the frozen rubric judge.','',
'## Held-out results','',
'| System | Mean criteria pass | All criteria passed | Input + output tokens per query | Points per 100k tokens |',
'|---|---:|---:|---:|---:|',
'| Archived Qwen4-35B-A3B | 61.6% | 23/80 | 52,969 | 127.76 |']
for k,label in [('native','Archived untrained Qwen3.5-4B, indexed tools'),*names.items()]:
    m=allm[k];lines.append(f"| {label} | {m['mean']:.2%} | {m['all']}/80 | {m['tokens']:,.0f} | {m['points']:.2f} |")
lines+=['','Mean criteria pass weights each task equally. All-pass requires every criterion on a task. Each scored row contains all 80 frozen IDs. The archived 35B and original 4B controls had different search interfaces and decoding budgets. One-time offline note writing consumed '+f"{summary['study_input']:,} input and {summary['study_output']:,} output tokens. Across 80 queries that adds {(summary['study_input']+summary['study_output'])/80:,.0f} tokens per query before training compute. The table counts all inference calls and excludes the one-time build, training and judging.",'',
'## What changed','']
for k,label in [('notes','Adding the frozen student wiki'),('training','Training the reader with the wiki fixed'),('wide_vs_native','Wider trained system against the archived indexed 4B'),('wide_vs_35b','Wider trained system against the 35B target'),('cards_vs_wide','Switching the wider model to source-linked cards'),('cards_vs_35b','Source-linked card system against the 35B target')]+([('verifier_vs_cards','Applying the evidence verifier'),('verified_vs_35b','Evidence verifier system against the 35B target'),('verified_vs_native','Evidence verifier system against the archived indexed 4B')] if gate['pass_gate'] else []):
    p=pairs[k];lo,hi=p['intervals'][0];lines.append(f"- {label} changed mean criteria pass by {p['mean_pp']:+.2f} percentage points (paired 95% interval {lo:+.2f} to {hi:+.2f}). It gained {p['gained']} full passes and lost {p['lost']}.")
lines+=['',f"Intervals resample the {len(families)} task families 10,000 times. They cover differences between observed runs. Seed and judge uncertainty remain.",'',
'## What the student learned','',
f"The 4B student produced {len(notes)} pages from {summary['files']:,} files. None contained the requested numbered citations. The study loop recovered original passages for its own claims using a five-token verbatim span and at least 55% content-word overlap. This verifies lexical support and can miss qualifications or contradictions. The source-withholding quizzes used a distractor from the same matter. These generated {summary['own_quizzes_available']} practice packets. The training pool contained {supplied['self-quiz']} self-quizzes and {supplied['train-request']} candidate reviews labeled by existing train-only qualifying-set rules. Across 16 GRPO updates the student sampled {len(practice)} rollouts, including {experienced['self-quiz']} on self-quizzes. Of the sampled reviews, {sum(x['decision'] is not None for x in practice)} began with a valid decision and {sum(x['grounded'] for x in practice)} contained an exact quote from a correctly numbered passage. Only {summary['variable_reward_groups']} of {len(practice)//4} sampled groups had within-group reward variation. The exact-quote reward supplied very little learning signal. The 35B supplied no notes, demonstrations, training labels or weights.",
'',
'The raw and own-notes controls both used frozen Study-Med to review twelve retrieved candidates and draft a final answer. The matched trained condition changed only the candidate reviewer. The wider trial averaged the trained weights with the original 4B instruction model, skimmed up to 48 matter pages, and read up to 18 in depth. One merged 4B model handled all its inference. This trial changes both retrieval and weights. Its result cannot isolate their individual contributions.', '', f"For the corrective notebook, the same merged 4B selected one exact source sentence per document before answering any question. All {summary['source_card_study']['cards']:,} selections were verified against their file paths and line numbers. This added {summary['source_card_study']['tokens']:,} offline tokens. Query-time retrieval combines the cards and raw passages, and the writer sees the selected sources. The model weights and 48/18 candidate budgets match the wider prose-notes condition. The original wiki still contributes to initial candidate ranking through the shared shortlist. This is an exploratory follow-up on a previously used benchmark.",'']
vtrain=summary['verification_training']
lines+=['',f"The follow-up binary verifier trained for {vtrain['steps']} updates on the same {vtrain['examples']} study and training-split examples. It received only the prompt and a source- or training-rule-checked label. We calibrated a single threshold on {gate['development_tasks']} development tasks with explicit qualifying sets. Development precision changed from {gate['baseline'][0]:.2%} to {gate['selected'][0]:.2%}, recall from {gate['baseline'][1]:.2%} to {gate['selected'][1]:.2%}, and F1 from {gate['baseline'][2]:.2%} to {gate['selected'][2]:.2%}. The predeclared gate required at least five points of precision improvement and strictly higher F1. It {'passed' if gate['pass_gate'] else 'did not pass'}. The threshold was frozen before reading held-out verifier predictions. Its held-out token count includes the original research and the added verification calls.",'']
for k in names:
    m=allm[k];lines.append(f"- {names[k]} produced the required headings in {m['formats']}/80 answers. Its detailed reading packets contained {m['covered']}/{m['gold']} qualifying matters on tasks with explicit lists, and covered the entire list for {m['all_retrieved']}/{m['explicit_sets']} such tasks. Unparseable judge verdicts counted as failures: {m['judge_unparseable']}.")
links=json.loads((OUT/'checkpoint-commits.jsonl').read_text().splitlines()[-1])
full=(OUT/'wide-model-commit.txt').read_text().strip()
lines+=['','## Checkpoints','',f"The final adapter applies to saksornr/Qwen3.5-4B-LawFirm-Study-240steps at revision 7a1feeaea6ef56e838027f995afe3b6d801e6c65. The wider prose and source-card trials use the same merged 4B weights. [Step-16 adapter](https://huggingface.co/saksornr/Qwen3.5-4B-LawFirm-LoRAs/tree/main/checkpoint-16) · [Merged 4B checkpoint](https://huggingface.co/your-name/engram-repro-grpo/tree/{full}/study-med/proactive-study/wide-model)"]
z=summary['closed_book'];lines+=['','## Closed-book recall','',f"The unblended step-16 adapter completed {len(probe_rows):,} frozen probes without notes or tools. Yes accuracy was {z['yes_acc']:.2%}, no accuracy {z['no_acc']:.2%}, balanced accuracy {z['balanced_acc']:.2%}, list recall {z['list_recall']:.2%}, and exact tool-output prediction {z['fig7_exact']:.2%}. These probes cover the original probe collection. The evaluation subset is also recorded in metrics.json.",'',
'## Research basis','',
'The published hierarchical summary has one index entry and page per matter, built from document openings before the task arrives. It scores 0.589 on area under an accuracy versus answer-budget curve, compared with 0.585 for eight parallel studies and 0.458 for their retrieval baseline. Those results use DeepSeek-V4-Flash and 120 tasks. Our own 80-task endpoint, student, judge, and context limits differ. [Paper, §6 and Appendix E](https://arxiv.org/html/2612.00191v1#S6) · [Reference note builder](https://github.com/ScalingIntelligence/proactive-compute/blob/main/harvey/build_summary.py)',
'','The reference implementation allows up to 400 opening words per file and a page up to 700 words. Our student has a smaller shared input budget per matter and retrieves selected pages at inference. Historical reuse of these 80 tasks limits claims about transfer to a new task set.']
best=max(names,key=lambda k:allm[k]['mean']);m=allm[best];ref=allm['35b'];d=m['stage']
lines[2:2]=[f"{names[best]} reached {m['mean']:.2%} mean criteria pass and {m['all']}/80 full passes. The archived 35B reached {ref['mean']:.2%} and {ref['all']}/80. The difference in mean was {(m['mean']-ref['mean'])*100:+.2f} percentage points.",'']
lines+=['','## Remaining errors','',f"On {m['explicit_sets']} tasks with an explicit qualifying set, the best-mean system listed {d.get('listed_true',0)} correct and {d.get('listed_extra',0)} extra matter IDs in its qualifying section. It omitted {d.get('omitted_outside_read',0)} required IDs that never reached detail reading and {d.get('omitted_after_read',0)} that did. This counts matter instances across tasks. The rubric score also depends on documents, conclusions and requested comparisons."]
if gate['pass_gate']:
    modelcommit=(OUT/'verifier-model-commit.txt').read_text().strip()
    lines+=['',f"[Binary evidence-verifier adapter](https://huggingface.co/saksornr/Qwen3.5-4B-LawFirm-LoRAs/tree/main/evidence-verifier)"]
brief='\n'.join(lines[lines.index('| System | Mean criteria pass | All criteria passed | Input + output tokens per query | Points per 100k tokens |'):next(i for i,x in enumerate(lines) if x.startswith('Mean criteria pass weights'))]).rstrip()+'\n\n[Full experiment report](continuation/proactive-study/report.md)\n'
(OUT/'summary.txt').write_text(brief)
path=OUT/'report.md';tmp=path.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(path)
