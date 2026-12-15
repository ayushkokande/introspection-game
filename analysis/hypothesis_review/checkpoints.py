"""CPU-only verification of existing S2 weights. No model or accelerator initialization."""

import torch
from evidence import lines, load, table, training_dirs

torch.set_num_threads(1)
rows = []
for d in training_dirs():
    if not (d / "ckpt.pt").is_file():
        continue
    state, lora = [
        torch.load(d / name, map_location="cpu", weights_only=True, mmap=True)
        for name in ("ckpt.pt", "lora.pt")
    ]
    step = state["step"]
    assert step == load(d / "args.json")["steps"] == lines(d / "train_log.jsonl")[-1]["step"]
    assert state["args"] == load(d / "run_identity.json")
    assert lora.keys() == state["lora"].keys()
    assert all(torch.isfinite(x).all() and torch.equal(x, state["lora"][k]) for k, x in lora.items())
    opt = state["opt"]["state"]
    assert all(torch.isfinite(v).all() for r in opt.values() for v in r.values() if torch.is_tensor(v))
    assert all(int(r["step"]) == step for r in opt.values())
    nz = sum(bool(x.count_nonzero()) for k, x in lora.items() if k.endswith("lora_B"))
    rows.append(
        dict(
            path=str(d),
            step=step,
            parameters=len(lora),
            nonzero_B=nz,
            matches_checkpoint=True,
            finite=True,
            device=str(next(iter(lora.values())).device),
        )
    )
    del state, lora, opt
table("checkpoints.csv", rows)
