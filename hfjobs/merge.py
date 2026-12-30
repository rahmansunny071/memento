"""Merge a LoRA checkpoint into its base and save it, on a CPU job (cents): RL starts from a merge.

python merge.py BASE ADAPTER_DIR OUT_DIR
"""

import shutil
import sys
import tempfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base, adapter, out = sys.argv[1:4]
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
before = model.model.layers[0].self_attn.q_proj.weight.clone()
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
change = (model.model.layers[0].self_attn.q_proj.weight - before).abs().max().item()
if not change:
    raise SystemExit("the merge changed nothing: wrong adapter?")
with tempfile.TemporaryDirectory() as tmp:  # a bucket mount wants whole files, written once
    model.save_pretrained(tmp, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(base).save_pretrained(tmp)
    Path(out).mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(tmp).iterdir()):
        shutil.copyfile(f, Path(out) / f.name)
        print(f.name, f.stat().st_size)
print("merged; largest change in the first q_proj:", change)
