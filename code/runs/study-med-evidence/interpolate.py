"""Midpoint between the original instruction model and the task-trained Study-Med reader."""
import json
import os
import shutil
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

root=Path(__file__).resolve().parents[2]
base=root/'checkpoints/base-qwen35'
study=root/'checkpoints/study-med'
reader=root/'checkpoints/study-med-verified-reader/final'
out=root/'checkpoints/study-med-midpoint-reader'
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
cfg=json.loads((reader/'adapter_config.json').read_text())
scale=cfg['lora_alpha']/cfg['r']
with safe_open(str(reader/'adapter_model.safetensors'),framework='pt') as f:
    adapter={k:f.get_tensor(k) for k in f.keys()}
patched=0
with safe_open(str(study/'model.safetensors'),framework='pt') as st:
    keys=set(st.keys()); index={}; total=0
    for piece in sorted(base.glob('*.safetensors')):
        part={}
        with safe_open(str(piece),framework='pt') as f:
            for k in f.keys():
                if k not in keys: continue
                sw=st.get_tensor(k); bw=f.get_tensor(k);assert sw.shape==bw.shape
                prefix='base_model.model.'+k.removesuffix('.weight')
                a=prefix+'.lora_A.weight'
                b=prefix+'.lora_B.weight'
                if a in adapter:
                    sw=sw.float()+scale*(adapter[b].float()@adapter[a].float())
                    patched+=1
                part[k]=torch.lerp(bw.float(),sw.float(),0.5).to(bw.dtype).contiguous()
                total+=part[k].numel()*part[k].element_size()
                index[k]=piece.name
        save_file(part,str(out/piece.name),metadata={'format':'pt'})
    assert keys==set(index) and 2*patched==len(adapter),(len(keys),len(index),patched,len(adapter))
for p in study.iterdir():
    if p.name.endswith(('.jinja','.json')) and p.name!='trainer_state.json':shutil.copy2(p,out/p.name)
(out/'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=total),weight_map=index)))
print('Merged and verified',len(keys),'tensors and',patched,'LoRA updates')
