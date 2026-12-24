"""Build a broader shortlist using only the question and matter library."""
import json,sys
from evidence import Library,ROOT,OUT
from prepare import ids
lib=Library(); split=sys.argv[1];dest=OUT/'packets'/('wide-'+split);dest.mkdir(exist_ok=True)
for tid in ids(split):
    f=dest/(tid+'.json')
    if f.exists():continue
    t=json.loads((ROOT/'data/tasks'/tid/'task.json').read_text())
    title=t['title']; q=t['instructions'].split('\n\nOutput:')[0].strip()
    matters=lib.shortlist(title,q,limit=48)
    group=[]
    for m in matters:
        prompt,docs=lib.packet(title,q,m,True)
        group.append(dict(matter=m,note=lib.notes[m]['note'],docs=docs))
    tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(task_id=tid,question=q,candidates=group)));tmp.replace(f)
    print(split,tid,flush=True)
