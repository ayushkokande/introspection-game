"""Agreement after training: greedy + 8 samples at T=1.0 on a task's eval questions, for the base model or the base
model plus a trained LoRA adapter.

Generation and scoring follow the E4 stage-1 sweep exactly (introspect.generate.run_pass with the 1.5B batch sizes of
agreement_sweep.BATCHES, then local_baseline.summarize), so the AUROC is comparable with stage 1. Run on the base
model with --seed 0, it should reproduce stage 1's seed-0 cell.

Usage:
    python scripts/post_agreement.py --task arcyn --data data/arc_formats_v1 --out runs/x/base-arcyn/post
    python scripts/post_agreement.py --task arcyn --data data/arc_formats_v1 --lora runs/x/arcyn-gold-s0/lora.pt \
        --out runs/x/arcyn-gold-s0/post
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from introspect.integrity import read_jsonl, validate_unique
from local_baseline import groups, summarize, write_json

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BATCH = (192, 32)  # prompts per batch for the greedy and the sampled pass (agreement_sweep.BATCHES, 1.5B)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=("arc4", "arc2", "arcyn"))
    ap.add_argument("--data", default="data/arc_formats_v1")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--lora", default="", help="adapter file (lora.pt); omit for the base model")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    import torch
    from importlib.metadata import version

    from agreement_sweep import verify_temperature
    from introspect.generate import Decoding, build_prompts, load_model, run_pass
    from introspect.lora import add_lora, load_lora_state
    from introspect.tasks import INSTRUCTIONS

    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    items = read_jsonl(Path(args.data) / f"{args.task}_eval.jsonl")
    validate_unique(items, args.task)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    adapter = hashlib.sha256(Path(args.lora).read_bytes()).hexdigest() if args.lora else None
    identity = {"model": args.model, "task": args.task, "lora": args.lora or None, "adapter_sha256": adapter,
                "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "max_new_tokens": args.max_new_tokens,
                "batches": list(BATCH), "data_sha256": hashlib.sha256(
                    (Path(args.data) / f"{args.task}_eval.jsonl").read_bytes()).hexdigest(),
                "packages": {k: version(k) for k in ("torch", "transformers", "numpy")},
                "gpu": torch.cuda.get_device_name()}
    old = out / "identity.json"
    if old.exists() and json.loads(old.read_text()) != identity:
        raise SystemExit(f"{old} differs from this run; use a new --out")
    write_json(old, identity)

    tokenizer, model = load_model(args.model, "cuda")
    if args.lora:
        add_lora(model, args.lora_r, args.lora_alpha)
        load_lora_state(model, torch.load(args.lora, map_location="cpu"))
        model.to("cuda")
    model.eval()
    prompts = build_prompts(tokenizer, [r["question"] for r in items], INSTRUCTIONS[args.task],
                            {"date_string": "26 Jul 2024"})
    sampled_name = f"t1_s{args.seed}"
    for name, do_sample, n, batch, seed in (("greedy", False, 1, BATCH[0], 0),
                                            (sampled_name, True, 8, BATCH[1], args.seed)):
        verify_temperature(tokenizer, model, prompts[0], 1.0, do_sample)
        timing = run_pass(tokenizer, model, items, prompts, Decoding(do_sample, n, args.max_new_tokens),
                          out / f"{name}.jsonl", seed, batch)
        print(json.dumps({"pass": name, **timing}), flush=True)

    qids = {r["qid"] for r in items}
    sampled = groups(out / f"{sampled_name}.jsonl", qids, 8)
    greedy = groups(out / "greedy.jsonl", qids, 1)
    summary, rows = summarize(items, sampled, greedy, args.seed)
    summary.update(task=args.task, lora=args.lora or None, adapter_sha256=adapter, sampling_seed=args.seed)
    write_json(out / f"{sampled_name}.summary.json", summary)
    write_json(out / f"{sampled_name}.per_question.json", rows)
    print(json.dumps({k: summary[k] for k in ("auroc", "agreement", "majority_expected", "greedy_correct",
                                              "readable", "mean_tokens")}), flush=True)


if __name__ == "__main__":
    main()
