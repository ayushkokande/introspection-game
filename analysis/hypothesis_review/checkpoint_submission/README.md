---
library_name: transformers
base_model:
- Qwen/Qwen2.5-1.5B-Instruct
- Qwen/Qwen2.5-3B-Instruct
datasets:
- allenai/ai2_arc
tags:
- lora
- reinforcement-learning
---

# When Agreement Becomes the Reward

**Course checkpoints · Ayush Kokande · New York University**

Each checkpoint contains the learned LoRA matrices for one training run. The included evaluator loads the matching frozen Qwen model and applies those matrices. You can run it independently of the code archive. You do not need to train, connect to a cluster, or provide personal credentials.

## Try a checkpoint

Extract the ZIP and open a terminal in `agreement-checkpoints/`. Use Python 3.12. The first two commands only use the standard library.

```bash
python -B evaluate.py --verify
python -B evaluate.py --list

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B evaluate.py --run arcyn-vote-s0 --out results/example
```

The example runs one verification question on CPU. It prints the generated response and compares the parsed answer with the original run. The archived model answered **yes** on this question. This checks that the model loads. A single question cannot measure accuracy.

The first evaluation needs internet access to download the public base model unless that revision is already cached. Add `--offline` to require a local Hugging Face cache. Each model size downloads separately. The evaluator uses the project's own LoRA implementation in `src/introspect/lora.py`. The SafeTensors files store its original parameter names and full float32 values. They require this loader. The package omits unchanged base weights and optimizer state.

## Evaluate a complete split

```bash
python -B evaluate.py --run arcyn-vote-s0 --limit 0 --device cuda --batch 64 --out results/vote
python -B evaluate.py --run arcyn-gold-s0 --limit 0 --device cuda --batch 64 --out results/gold
python -B evaluate.py --run arc4-certainty-3b-s0 --limit 0 --device cuda --batch 64 --out results/large
```

The original jobs used an A100 with 80 GB and bfloat16. CUDA mode requires bfloat16. Reduce the batch if needed, or use `--device cpu --batch 1` for float32 inference. Full CPU evaluation can take considerable time. Every command needs a fresh output directory. Changing hardware, precision, batch size or software can change greedy answers. The original training package versions appear in `manifest.json`. The accompanying code archive replays the saved results without inference.

Each evaluation saves responses in `eval_adapter.jsonl`, a summary in `eval_adapter.json` and the comparison with the archived keys in `comparison.json`. The first summary uses all evaluated questions. For a complete run, use `report_accuracy` in the comparison file for the study's denominator. The original ARC study and Format follow-up excluded a question whose stem appeared in development, leaving 294 of 295 questions. The separate self-certainty experiment used all 295. The evaluator applies the exclusion after generation so it preserves the original ordering and batches. It uses the last boxed answer and counts unreadable responses as incorrect.

## Find a run

| Run ID pattern | Training condition | Seeds |
| --- | --- | --- |
| `arcyn-{vote,gold}-sN` | Yes/no verification | 0–4 |
| `arc2-{vote,gold}-sN` | Two choices | 0–4 |
| `arc4-{vote,gold}-sN` | Four choices | 0–4 |
| `arcyn-format-sN` | Reward a readable answer | 0–4 |
| `arcyn-random-sN` | Random reward | 0–1 |
| `arc4-mix2-sN` | Two labeled questions per batch | 0–2 |
| `arc4-mix4-sN` | Four labeled questions per batch | 0–4 |
| `arc4-certainty-1.5b-sN` and `arc4-certainty-3b-sN` | Self-certainty reward | 0–4 each |

Use a concrete ID from `--list`. The [1.5B base](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) applies to all runs except those marked `3b`, which use the [3B base](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1). The original E4 training logs only recorded the model name. For those runs the loader uses the revision pinned in the companion sampling study. The later runs recorded their revisions in the training setup.

## Audit the files

- `inventory.csv` indexes the 55 final adapters, with the seed, score, run condition and both hashes. Each adapter is the final state after 32 updates. The 42 original runs and 3 additional Format runs form the ARC study. The other 10 cover self-certainty. Smoke tests and development pilots are excluded.
- `manifest.json` records the rank, alpha, base revision, question exclusion and hashes per run. The export checked every tensor byte against its source. The source file hash refers to the original PyTorch serialization. The distribution file hash covers the converted SafeTensors file.
- `post_identity_matched` records whether the archived sampling pass supplied a separate adapter hash that matched. Verification Vote seeds 2–4 and the self-certainty runs have no such sampling record. All original ARC exports were checked against their storage checksums.
- `data/` contains the evaluation questions derived from [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc). `reference.json` contains the archived answer keys by question ID. The model sees only the question and the original task instruction.
- `SHA256SUMS` covers the weights, code, inputs and references. If downloading individual files, keep all supporting files and just the desired file in `weights/`. The `--run` command checks that subset. Use `--verify` for a full download.
