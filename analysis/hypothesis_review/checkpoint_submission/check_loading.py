"""Check every adapter against its pinned base, entirely on CPU."""
import gc
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str((Path(sys.argv[1]) if len(sys.argv)>1 else HERE / "agreement-checkpoints").resolve()))
import evaluate as ev
from introspect.lora import lora_disabled
from introspect.generate import build_prompts
import grpo


@torch.inference_mode()
def check_group(group, key):
    tokenizer, model = ev.base(next(iter(group.values())), "cpu", offline=True)
    assert model.device.type == "cpu"
    checks = {}
    baseline = {}
    encoded = {}
    for name, info in group.items():
        task = info["task"]
        if task not in encoded:
            question = grpo.load_items(ev.ROOT/"data", task + "_eval")[0]["question"]
            prompt = build_prompts(tokenizer,[question],grpo.INSTRUCTIONS[task],grpo.TEMPLATE_KWARGS)
            encoded[task] = tokenizer(prompt,return_tensors="pt",add_special_tokens=False)
            with lora_disabled(model):
                baseline[task] = model(**encoded[task], use_cache=False, logits_to_keep=1).logits
        ev.attach(model, name, info)
        scores = model(**encoded[task], use_cache=False, logits_to_keep=1).logits
        delta = (scores - baseline[task]).abs().max().item()
        if not torch.isfinite(scores).all() or not delta > 0:
            raise ValueError(name)
        checks[name] = dict(model=key[0], device=model.device.type, finite=True, max_logit_change=delta)
        print(name,"loaded, finite, changes logits",flush=True)
    return checks


torch.set_num_threads(4)
runs = ev.check_files()
models = {}
for name, info in runs.items():
    key = tuple(info[k] for k in ("model","revision","lora_r","lora_alpha"))
    models.setdefault(key,{})[name]=info
report = {}
for key, group in models.items():
    report.update(check_group(group,key))
    gc.collect()
assert report.keys() == runs.keys()
(HERE / "loading_checks.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
print(len(report),"adapters verified on CPU")
