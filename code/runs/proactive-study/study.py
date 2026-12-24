"""Build a query-blind, source-linked wiki with the frozen student model."""
import json
from pathlib import Path
from vllm import LLM, SamplingParams
from engram_repro.env.notes import build

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
WORK = Path((ROOT / 'runtime/local-corpus.path').read_text().strip()) / 'workspace'


def main():
    pages = OUT / 'pages'
    pages.mkdir(exist_ok=True)
    model = LLM(model=str(ROOT / 'checkpoints/study-med'), gpu_memory_utilization=.38,
                kv_cache_memory_bytes=6442450944, language_model_only=True, enforce_eager=True,
                max_model_len=16384, max_num_seqs=20, seed=23)
    tok = model.get_tokenizer()
    missing = [m for m in sorted((WORK / 'matters').iterdir()) if not (pages / (m.name+'.json')).exists()]
    for start in range(0, len(missing), 32):
        requests, rows = [], []
        for matter in missing[start:start+32]:
            files = sorted(matter.rglob('*.md'))
            words = min(400, 7200 // len(files))
            labels = [f"[{i}] {f.relative_to(matter)}" for i,f in enumerate(files,1)]
            overhead=sum(len(tok.encode(label,add_special_tokens=False))+5 for label in labels)
            limit = (14900-overhead) // len(files)
            if limit<1: raise ValueError((matter.name,overhead))
            excerpts = []
            for i, file in enumerate(files,1):
                body = ' '.join(' '.join(file.read_text(errors='replace').splitlines()[2:]).split()[:words])
                excerpts.append(f'[{i}] {file.relative_to(matter)}\n'+tok.decode(tok.encode(body,add_special_tokens=False)[:limit]))
            prompt = f'Study matter {matter.name} before any research question arrives. The first line of your wiki should give client, counterparties, engagement, year and status. Then write concise separate lines on outcomes, executed instruments, distinctive terms, amounts, dates and unresolved conditions. Identify the numbered source [n] for each fact. Distinguish draft from signed. Use only facts evidenced in these document openings. Omit conjecture and generic advice.\n\n'+'\n\n'.join(excerpts)
            msg=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
            if len(msg)>15700: raise ValueError((matter.name,len(msg)))
            requests.append({'prompt_token_ids':msg})
            rows.append(dict(matter=matter.name,paths=[str(p.relative_to(WORK)) for p in files],input_tokens=len(msg)))
        answers=model.generate(requests, SamplingParams(temperature=0,max_tokens=650))
        for row,answer in zip(rows,answers):
            out=answer.outputs[0]; row.update(note=out.text,output_tokens=len(out.token_ids),finish=out.finish_reason)
            if len(out.text.split())<15: raise ValueError(row['matter'])
            path=pages/(row['matter']+'.json'); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(row)); tmp.replace(path)
        print('Saved',len(list(pages.glob('*.json'))),'matter pages',flush=True)
    notes=OUT/'notes.jsonl'; notes.write_text(''.join(p.read_text()+'\n' for p in sorted(pages.glob('*.json'))))
    build(notes, OUT/'notes.sqlite3')

if __name__=='__main__': main()
