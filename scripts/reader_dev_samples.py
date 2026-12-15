"""Sample answers on TRAIN questions, for developing an answer reader without looking at evaluation answers.

For each model and task: 50 training questions (seed 1, never the evaluation split), 8 samples at T=1.0 and one
greedy answer, written to ``<out>/<model>/<task>/{greedy,t1.0}.jsonl``. Same prompts, token limits and plain
decoding as the agreement sweep.

    PYTHONPATH=src:scripts python scripts/reader_dev_samples.py --out runs/reader_dev_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    import torch
    from huggingface_hub import snapshot_download

    from agreement_sweep import BATCHES, slug, verify_temperature
    from introspect.generate import Decoding, build_prompts, load_model, run_pass
    from introspect.integrity import read_jsonl
    from introspect.tasks import INSTRUCTIONS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/agreement_sweep.json")
    ap.add_argument("--revisions", type=Path, default=ROOT / "runs/agreement_sweep_v1/revisions")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    for model_name in cfg["models"]:
        revision = json.loads((args.revisions / f"{slug(model_name)}.json").read_text())["revision"]
        tokenizer, model = load_model(snapshot_download(model_name, revision=revision, local_files_only=True), "cuda")
        greedy_batch, sample_batch = BATCHES[slug(model_name)]
        for task in cfg["tasks"]:
            train = read_jsonl(ROOT / cfg["data"] / f"{task}_train.jsonl")
            idx = sorted(np.random.default_rng(1).permutation(len(train))[: args.n])
            items = [train[i] for i in idx]
            folder = args.out / slug(model_name) / task
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "questions.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
            prompts = build_prompts(tokenizer, [it["question"] for it in items], INSTRUCTIONS[task],
                                    {"date_string": "26 Jul 2024"})
            limit = cfg["max_new_tokens"][task]
            for name, temp, do_sample, n, batch in (("greedy", 1.0, False, 1, greedy_batch),
                                                    ("t1.0", 1.0, True, 8, sample_batch)):
                verify_temperature(tokenizer, model, prompts[0], temp, do_sample)
                run_pass(tokenizer, model, items, prompts, Decoding(do_sample, n, limit), folder / f"{name}.jsonl",
                         0, batch)
                print(json.dumps({"model": model_name, "task": task, "pass": name}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
