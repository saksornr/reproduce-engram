"""Development-set note retrieval coverage. This diagnostic scores the prefetch only."""
import json
import re
from collections import Counter
from pathlib import Path
from engram_repro.env.notes import search
from engram_repro.env.evidence import EvidenceIndex
from engram_repro.grade.rules import classify
root=Path(__file__).resolve().parents[2]
run=Path(__file__).resolve().parent
corpus=Path((root/'runtime/local-corpus.path').read_text().strip())
raw=EvidenceIndex(corpus/'evidence.sqlite3')
results={}
for name in ['raw','raw_and_notes']:
    counts=Counter()
    for tid in (root/'runs/grpo-study-med/dev.txt').read_text().split():
        task=json.loads((root/'data/tasks'/tid/'task.json').read_text())
        title=task['title']
        hits=raw.hits(title,14)
        paths=[(h.matter,h.path.lower()) for h in hits]
        matters={h.matter for h in hits}
        if name=='raw_and_notes':
            for line in search(run/'notes.sqlite3',title).splitlines():
                mat=line.split(':',1)[0]
                matters.add(mat)
                paths.append((mat,line.lower()))
        for c in task['criteria']:
            r=classify(c)
            if not r or not r.matter: continue
            counts[r.kind+'_total']+=1
            found=r.matter in matters if not r.files else any(m==r.matter and any(f+'.md' in path for f in r.files) for m,path in paths)
            counts[r.kind+'_found']+=int(found)
    results[name]=dict(counts)
print(results)
(run/'index-coverage.json').write_text(json.dumps(results,indent=2)+'\n')
