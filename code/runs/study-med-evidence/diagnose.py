"""Frozen reading comparison on four development tasks with named source documents."""
import json
import random
import sys
from pathlib import Path

from engram_repro.env.evidence import EvidenceIndex
from engram_repro.env.prompts import SYSTEM_PROMPT, task_user_message
from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
corpus = Path((ROOT / "runtime/local-corpus.path").read_text().strip())
index = EvidenceIndex(corpus / "evidence.sqlite3")
sources = {
    "088": [("1018-00006","license-agreement-execution","exclusive license"), ("1018-00006","supply-agreement-api","execution date")],
    "107": [("1012-00006","settlement-agreement-mutual-release","judgment")],
    "233": [("1001-00006","tax-opinion-letter","more likely than not")],
    "238": [("1001-00006","closing-tax-memorandum","indemn"), ("1015-00005","tax-indemnity-agreement","indemn")],
}
assert set(sources) <= set((ROOT/"runs/grpo-study-med/dev.txt").read_text().split())
def main():
    model=sys.argv[1]
    llm=LLM(model=str(ROOT/"checkpoints"/model),gpu_memory_utilization=.38,max_model_len=12288,enforce_eager=True,language_model_only=True,kv_cache_memory_bytes=3221225472,max_num_seqs=12)
    tok=llm.get_tokenizer()
    requests=[]; meta=[]
    for tid, refs in sources.items():
        task=json.loads((ROOT/"data/tasks"/tid/"task.json").read_text())
        hits=index.hits(task["title"],limit=14)
        proof=[]
        for matter, name, phrase in refs:
            path,=(corpus/"workspace/matters"/matter).rglob(name+".md")
            lines=path.read_text().splitlines()
            matches=[line for line in lines if phrase in line.lower().replace("-"," ")]
            if not matches: raise ValueError((tid,phrase))
            proof.append(str(path.relative_to(corpus/"workspace"))+"\n"+"\n".join(lines[:9]+[m[:1100] for m in matches[:5]]))
        distractors=[h.render() for h in hits if h.matter not in {r[0] for r in refs}][:5]
        mixed=proof+distractors
        random.Random(int(tid)).shuffle(mixed)
        for mode, packet in [('retrieved',[h.render() for h in hits]),('verified',proof),('mixed',mixed)]:
            msgs=[dict(role='system',content=SYSTEM_PROMPT),dict(role='user',content=task_user_message(task)+'\nAnswer from these source passages.\n\n'+'\n\n'.join(packet))]
            requests.append(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False))
            meta.append(dict(task_id=tid,condition=mode,model=model))
    answers=llm.generate(requests,SamplingParams(temperature=0,max_tokens=1200))
    d=ROOT/'runs'/('evidence-diagnostic-'+model);d.mkdir(exist_ok=True)
    with (d/(d.name+'.eval.jsonl')).open('w') as f:
        for m,a in zip(meta,answers): f.write(json.dumps(m|{'answer':a.outputs[0].text})+'\n')

if __name__ == '__main__':
    main()
