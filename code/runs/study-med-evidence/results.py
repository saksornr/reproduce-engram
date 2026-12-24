from pathlib import Path
import json
import sys
from statistics import mean
from engram_repro.grade.rules import load_tasks
from engram_repro.report.continuation import audited_rows
from engram_repro.report.study_med import summarize_rows
from engram_repro.report.build import jl, probe_score

root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
selected=json.loads((out/'selection.json').read_text())
runs=[('Base Qwen, indexed tools','qwen35-indexed-control'),('Study-Med, indexed tools','study-med-indexed-control'),
      ('Previous Study-Med GRPO, indexed tools','grpo-study-med-research'),('Base Qwen, notes','study-notes-control-base-qwen35'),
      ('Study-Med, notes','study-notes-control-study-med'),('Study-Med + full-rubric GRPO step 8, notes','study-notes-grpo-step-8'),('Verified Study-Med reader averaged with base Qwen, notes' if selected['candidate']=='midpoint' else selected['label'],selected['test_run'])]
ids=set((root/'engram-repro/splits/eval.txt').read_text().split()[:80])
tasks=load_tasks(root/'data/tasks')
scores=[]
for label,name in runs:
    p=root/'runs'/name/'judged'/(name+'.eval.judged.jsonl')
    rs=audited_rows(p,tasks,ids,require_all=True)
    scores.append(summarize_rows(rs,tasks,80,label))
raw_name='study-midpoint-original-index'
raw=audited_rows(root/'runs'/raw_name/'judged'/(raw_name+'.eval.judged.jsonl'),tasks,ids,require_all=True)
raw_score=summarize_rows(raw,tasks,80,'Selected reader, original index')
metrics={'original_index_ablation':raw_score,'scores':scores,'selection':selected,'audit':json.loads((out/'reward-audit.json').read_text()),
         'diagnostic':json.loads((out/'reader-diagnostic.json').read_text()),'notes':json.loads((out/'index-coverage.json').read_text())}
note_rows=jl(out/'notes.jsonl'); metrics['note_build_tokens']=sum(r['usage']['total_tokens'] for r in note_rows)
probe_path=root/'runs'/selected['test_run']/(selected['test_run']+'.probes.jsonl')
if probe_path.is_file():
    probes=jl(probe_path)
    frozen=jl(root/'artifacts/ch-runs/agents/probes.jsonl')+jl(root/'artifacts/ch-runs/agents/fig7.jsonl')
    assert [{k:v for k,v in r.items() if k not in ('response','model')} for r in probes]==frozen
    metrics['probes']=probe_score(probes)
(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
for s in scores: print(s['model'],s['mean_criteria_all_80'],s['all_pass_tasks'],s.keys() if s==scores[0] else '')
